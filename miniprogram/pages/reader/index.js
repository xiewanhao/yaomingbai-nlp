const { request, requireLogin, photoResult } = require('../../lib/api');
const { evidence } = require('../../lib/evidence');
const sample = require('../../data/sample');
Page({
  data:{ busy:false, status:'', error:'', title:'', image:'', points:[], selected:null, fullText:'', offline:false, showFull:false, editing:false, input:'' },
  onShow() {
    if (this.owner && this.owner !== getApp().globalData.token) this.resetResult();
  },
  resetResult() {
    this.owner = '';
    this.setData({title:'',image:'',points:[],selected:null,fullText:'',offline:false,showFull:false,input:'',editing:false,status:'',error:''});
  },
  present(result, lines, image, offline) {
    const points = evidence(result, lines);
    this.owner = offline ? '' : getApp().globalData.token;
    this.setData({points, selected:points[0] || null, fullText:result.text, image, offline, title:offline?'教学样张结果':'本次识别结果', editing:false, input:'', showFull:!points.length, error:''});
  },
  sample() {
    this.present({text:sample.ocr.text,points:sample.points},sample.ocr.lines,'/assets/leaflet.jpg',true);
    this.setData({status:''});
  },
  async choose(e) {
    if (this.data.busy || !requireLogin()) return;
    try {
      const pick = await new Promise((resolve,reject) => wx.chooseMedia({count:1,mediaType:['image'],sourceType:[e.currentTarget.dataset.source],success:resolve,fail:reject}));
      const file = pick.tempFiles[0];
      if (file.size > 12*1024*1024) throw new Error('图片超过 12 MB，请裁剪后重试。');
      this.resetResult();
      this.setData({busy:true,status:'正在识别并复核小字…'});
      const raw = await new Promise((resolve,reject) => wx.getFileSystemManager().readFile({filePath:file.tempFilePath,success:r=>resolve(r.data),fail:reject}));
      const {result,lines} = photoResult(await request('read-photo',raw,true));
      this.present(result,lines,file.tempFilePath,false);
    } catch (e) {
      if (!/cancel/i.test(e.errMsg || '')) this.setData({error:e.message || '读取图片失败，请重试。'});
    } finally { this.setData({busy:false,status:''}); }
  },
  toggleEditor(){ this.setData({editing:!this.data.editing,error:''}); },
  type(e){ this.setData({input:e.detail.value}); },
  async analyze(){
    if(this.data.busy || !requireLogin()) return;
    const text=this.data.input.trim();
    if(!text) return this.setData({error:'请先输入说明书原文。'});
    this.setData({busy:true,error:'',status:'正在提取用药信息…'});
    try { this.present(await request('extract',{text,language:'auto'}),[],'',false); }
    catch(e){this.setData({error:e.message});}
    finally {this.setData({busy:false,status:''});}
  },
  select(e){this.setData({selected:this.data.points[e.currentTarget.dataset.id]});},
  toggleFull(){this.setData({showFull:!this.data.showFull});},
  save(){
    if(!this.owner || !requireLogin() || this.owner!==getApp().globalData.token) return;
    getApp().globalData.draft={text:this.data.fullText};
    wx.navigateTo({url:'/pages/medicine/index'});
  }
});
