const {request}=require('../../lib/api');
Page({
  data:{register:false,name:'',password:'',busy:false,error:''},
  field(e){this.setData({[e.currentTarget.dataset.key]:e.detail.value});},
  toggle(){this.setData({register:!this.data.register,error:''});},
  async submit(){
    if(this.data.busy)return;
    const {name,password,register}=this.data;
    if(!name || !password)return this.setData({error:'请填写账号和密码。'});
    this.setData({busy:true,error:''});
    try{
      const user=await request(register?'register':'login',{name,password});
      Object.assign(getApp().globalData,{token:user.token,user:user.name,draft:null});
      this.setData({password:''});wx.navigateBack();
    }catch(e){this.setData({error:e.message});}finally{this.setData({busy:false});}
  }
});
