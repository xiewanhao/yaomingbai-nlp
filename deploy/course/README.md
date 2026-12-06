# 药明白课程网站

本包包含网页、账号与用药存档服务、中文照片 V17 管线、中文文本模型和英文模型，以及复读说明书小字所用的 OCR 权重。适用于课程演示。公网主域名为 `yaomingbai.help`。

## 在服务器启动

1. 准备一台可以运行 Linux 容器、已安装 Docker Engine 和 Compose 的主机。首次构建需要联网安装系统及 Python 依赖。
2. 阿里云域名实名认证通过后，将根域名和 `www` 指向该主机的公网地址。让公网流量可以访问主机的 TCP 80 和 443 端口。Python 服务只在容器内部网络监听。
3. 解压完整部署包，从解压目录运行以下命令。

```sh
docker compose -f deploy/course/compose.yaml up -d --build
docker compose -f deploy/course/compose.yaml logs --tail=100 https reader
```

Caddy 在 DNS 生效后为两个域名申请证书，并把 `www` 重定向到主域名。从手机打开 `https://yaomingbai.help`，用演示账号登录，选择「药品说明书识别」，上传一张公开教学样张。核对提取结果后，可以把条目保存到自己的存档。

## 数据存放

账号和药物存档在 `archive` 命名卷中，证书在单独的卷中。更新应用时复用这些卷。迁移主机时应单独备份数据卷。删除卷将删除其中的数据。演示请用虚构账号和教学资料。
