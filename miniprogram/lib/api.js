const { apiBase } = require('../config');
function clearSession() {
  const app = getApp().globalData;
  Object.assign(app, { token: '', user: '', draft: null });
}
function requireLogin() {
  if (getApp().globalData.token) return true;
  wx.navigateTo({ url: '/pages/account/index' });
  return false;
}
function request(action, data = {}, binary = false) {
  const session = getApp().globalData;
  const token = session.token;
  const header = { 'content-type': binary ? 'application/octet-stream' : 'application/json' };
  if (token) header.Authorization = 'Bearer ' + token;
  return new Promise((resolve, reject) => wx.request({
    url: apiBase + '/api/' + action, method: 'POST', data, header,
    timeout: 120000, dataType: binary ? 'text' : 'json',
    success(res) {
      if (token && token !== session.token) return reject(new Error('登录状态已改变'));
      if (res.statusCode === 401 && token) clearSession();
      if (res.statusCode !== 200) {
        let body = res.data;
        if (typeof body === 'string') { try { body = JSON.parse(body); } catch (_) {} }
        return reject(new Error((body && body.error) || '服务暂时无法处理请求'));
      }
      resolve(res.data);
    },
    fail() { reject(new Error('无法连接识别服务。教学样张可离线查看。')); }
  }));
}
function photoResult(payload) {
  const rows = String(payload).trim().split(/\r?\n/);
  const last = JSON.parse(rows[rows.length - 1]);
  if (last.state !== 'final') throw new Error(last.error || (last.state === 'empty' ? '没有识别到文字，请重新拍摄。' : '识别未完成，请重试。'));
  return { result: last.result, lines: last.ocr.lines };
}
module.exports = { request, requireLogin, clearSession, photoResult };
