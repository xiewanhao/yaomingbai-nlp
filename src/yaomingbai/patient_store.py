"""Per-account credentials, short-lived sessions and private medication records."""
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import time
import unicodedata
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import UUID


class ApiProblem(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def default_path():
    base = Path(os.getenv('LOCALAPPDATA') or Path.home()) / 'Yaomingbai' / 'private'
    return base / 'archive.sqlite3'


@contextmanager
def connection(path):
    with closing(sqlite3.connect(path, timeout=15)) as db:
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        with db:
            yield db


def initialize(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with connection(path) as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS users(
          id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, salt BLOB NOT NULL, digest BLOB NOT NULL);
        CREATE TABLE IF NOT EXISTS sessions(
          token BLOB PRIMARY KEY, owner INTEGER NOT NULL REFERENCES users(id), expires INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS login_limits(
          ip TEXT PRIMARY KEY, count INTEGER NOT NULL, since INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS medicines(
          owner INTEGER NOT NULL REFERENCES users(id), id TEXT NOT NULL, revision INTEGER NOT NULL,
          data TEXT NOT NULL, PRIMARY KEY(owner,id));
        """)


def password_key(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=32768, r=8, p=1, maxmem=64*1024*1024)


def authenticate(path, data, register, ip):
    name, password = data.get('name'), data.get('password')
    if not isinstance(name, str) or not isinstance(password, str):
        raise ApiProblem(400, '请输入账号和密码。')
    if register:
        if not re.fullmatch(r'(?=.*[A-Za-z])(?=.*[0-9])[A-Za-z0-9]{2,48}', name):
            raise ApiProblem(400, '账号须为 2–48 位英文字母和数字，两者都要有。')
        if not (8 <= len(password) <= 128 and re.search('[A-Za-z]',password) and re.search('[0-9]',password)):
            raise ApiProblem(400, '密码须为 8–128 位，包含英文字母和数字，可加符号。')
    name = unicodedata.normalize('NFKC', name.strip()).casefold()
    if not re.fullmatch(r'[\w.-]{2,48}', name) or not 8 <= len(password) <= 128:
        raise ApiProblem(400, '请输入注册时使用的账号和密码。')
    now = int(time.time())
    with connection(path) as db:
        db.execute('DELETE FROM login_limits WHERE since < ?', (now-600,))
        db.execute('INSERT INTO login_limits VALUES (?,1,?) ON CONFLICT(ip) DO UPDATE SET count=count+1', (ip,now))
        attempts = db.execute('SELECT count FROM login_limits WHERE ip=?',(ip,)).fetchone()[0]
    if attempts > 35:
        raise ApiProblem(429, '尝试次数过多，请稍后再试。')
    with connection(path) as db:
        if register:
            salt = secrets.token_bytes(16)
            digest = password_key(password, salt)
            try:
                db.execute('INSERT INTO users(name,salt,digest) VALUES (?,?,?)',(name,salt,digest))
            except sqlite3.IntegrityError:
                raise ApiProblem(409, '该账号名已被使用。') from None
        user = db.execute('SELECT * FROM users WHERE name=?',(name,)).fetchone()
        if not register:
            guess = password_key(password, user['salt'] if user else bytes(16))
            if not user or not hmac.compare_digest(guess, user['digest']):
                raise ApiProblem(401, '账号或密码有误。')
        token = secrets.token_urlsafe(32)
        db.execute('DELETE FROM sessions WHERE expires<=?',(now,))
        db.execute('INSERT INTO sessions VALUES (?,?,?)',(token_hash(token),user['id'],now+3600))
    return {'token':token,'name':name}


def token_hash(token):
    return hashlib.sha256(token.encode()).digest()


def owner_for(path, token):
    if not token or len(token)>80:
        raise ApiProblem(401, '请重新输入账号密码。')
    with connection(path) as db:
        row = db.execute('SELECT owner FROM sessions WHERE token=? AND expires>?',(token_hash(token),time.time())).fetchone()
    if not row:
        raise ApiProblem(401, '登录已过期，请重新登录。')
    return row[0]


def logout(path, token):
    with connection(path) as db:
        db.execute('DELETE FROM sessions WHERE token=?',(token_hash(token),))


def records(path, owner):
    with connection(path) as db:
        rows=db.execute('SELECT id,revision,data FROM medicines WHERE owner=? ORDER BY rowid DESC',(owner,))
        return [dict(json.loads(r['data']),id=r['id'],revision=r['revision']) for r in rows]


def bounded(data, key, limit, required=False):
    value=data.get(key,'')
    if not isinstance(value,str) or len(value)>limit or (required and not value.strip()):
        raise ApiProblem(400,'请检查药品资料的必填项和长度。')
    return value.strip()


def save(path, owner, data, delete=False):
    try:
        mid=str(UUID(str(data.get('id',''))))
    except ValueError:
        raise ApiProblem(400,'药品编号无效。') from None
    revision = data.get('revision',0)
    if type(revision) is not int or revision<0:
        raise ApiProblem(400,'记录版本无效。')
    with connection(path) as db:
        if delete:
            changed=db.execute('DELETE FROM medicines WHERE owner=? AND id=? AND revision=?',(owner,mid,revision))
        else:
            item={k:bounded(data,k,n,k in ('name','text')) for k,n in
                  [('name',100),('text',12000),('meal',100),('dose',120)]}
            active=data.get('active')
            times=data.get('times',[])
            ingredients=data.get('ingredients',[])
            if (type(active) is not bool or not isinstance(times,list) or len(times)>24 or
                not all(isinstance(t,str) and re.fullmatch(r'(?:[01]\d|2[0-3]):[0-5]\d',t) for t in times)
                or not isinstance(ingredients,list) or len(ingredients)>100 or
                not all(isinstance(i,str) and 1<len(i.strip())<=80 for i in ingredients)):
                raise ApiProblem(400,'请检查活性成分、计划状态和提醒时间。')
            if active and data.get('confirmed') is not True:
                raise ApiProblem(400,'请先核对说明书和每日计划。')
            item.update(active=active,times=sorted(set(times)),ingredients=list(dict.fromkeys(i.strip() for i in ingredients)))
            payload=json.dumps(item,ensure_ascii=False)
            if revision==0:
                try:
                    db.execute('INSERT INTO medicines VALUES (?,?,1,?)',(owner,mid,payload))
                except sqlite3.IntegrityError:
                    raise ApiProblem(409,'这条记录已保存，请刷新药品列表。') from None
                return
            changed=db.execute('UPDATE medicines SET data=?,revision=revision+1 WHERE owner=? AND id=? AND revision=?',
                               (payload,owner,mid,revision))
        if not changed.rowcount:
            raise ApiProblem(409,'记录已变更或不存在，请刷新档案后重试。')
