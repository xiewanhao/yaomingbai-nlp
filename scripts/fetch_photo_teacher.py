"""Download public safetensors for a local annotation teacher with size and SHA checks."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from pathlib import Path
import shutil
import time
import requests

REPO="Qwen/Qwen3-4B-Instruct-2507"
ROOT=Path("models/base/qwen3-4b-instruct-2507")
CHUNK=32*1024**2


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def fetch_part(job):
    url,part,a,b,size=job
    if part.exists() and part.stat().st_size==b-a+1:return
    for attempt in range(6):
        try:
            mirror = (url.replace("www.modelscope.cn/models","huggingface.co").replace("/resolve/master/","/resolve/main/"),
                      url,url.replace("www.modelscope.cn/models","hf-mirror.com").replace("/resolve/master/","/resolve/main/"))[attempt%3]
            with requests.get(mirror,headers={"Range":f"bytes={a}-{b}"},params={"part":a},stream=True,timeout=(10,40)) as response:
                response.raise_for_status()
                if response.status_code!=206 and b-a+1!=size:raise ValueError("Server ignored byte range")
                if response.status_code==206 and response.headers.get("Content-Range")!=f"bytes {a}-{b}/{size}":
                    raise ValueError("Unexpected byte range")
                with part.open("wb") as output:
                    for chunk in response.iter_content(1024**2):output.write(chunk)
            if part.stat().st_size!=b-a+1:raise ValueError("Incomplete range")
            return
        except (requests.RequestException,ValueError):
            if attempt==5:raise
            time.sleep(1+attempt)


if __name__=="__main__":
    ROOT.mkdir(parents=True,exist_ok=True)
    response=requests.get(f"https://www.modelscope.cn/api/v1/models/{REPO}/repo/files",
                          params=dict(Revision="master",Recursive="true"),timeout=15)
    response.raise_for_status()
    for file in response.json()["Data"]["Files"]:
        name=file["Name"]
        if name.startswith(".") or file["Type"]!="blob":continue
        final=ROOT/name
        if final.exists() and checksum(final)==file["Sha256"].lower():continue
        size=file["Size"]
        url=f"https://www.modelscope.cn/models/{REPO}/resolve/master/{name}"
        parts=[(url,ROOT/f"{name}.part-{a}",a,min(a+CHUNK,size)-1,size) for a in range(0,size,CHUNK)]
        with ThreadPoolExecutor(6) as workers:list(workers.map(fetch_part,parts))
        staged=final.with_suffix(final.suffix+".partial")
        with staged.open("wb") as out:
            for _,part,*_ in parts:
                with part.open("rb") as source:shutil.copyfileobj(source,out)
        if checksum(staged)!=file["Sha256"].lower():raise ValueError(f"SHA256 failed for {name}")
        staged.replace(final)
        for _,part,*_ in parts:part.unlink()
        print(name,size,flush=True)
