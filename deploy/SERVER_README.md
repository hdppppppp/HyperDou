# HyperDou-Net CPU Docker 测试包

用于 Linux x86-64 / AMD64 服务器，建议 Ubuntu 24.04。需要已有 Docker Engine 和 Compose v2。
全部 Python 依赖、编译后的 Rust 扩展和固定版本模型权重已包含在镜像中。
首次启动无需联网、无需 pip/cargo、无需本地或服务器训练。

## 导入和启动

将同一次 Release 中的镜像包、compose.yaml、SHA256SUMS、performance.json、image-id.txt、
source-revision.txt、本文件放到服务器同一个目录。

```sh
sha256sum -c SHA256SUMS
gzip -dc hyperdou-cpu-linux-amd64.tar.gz | docker load
docker compose up -d
curl http://127.0.0.1:8000/healthz
docker compose logs --tail=100
```

compose 限制服务容器最多使用 2 CPU、2 GiB 内存、禁用 swap，单进程、单推理线程。
这不包含操作系统、Docker、业务后端或数据库的占用；整台 2 GB 服务器仍需实机观察。
默认端口只监听 127.0.0.1:8000。后端在另一容器时，可加入共同的 Docker 私有网络，
使用服务名 hyperdou:8000 调用。需要调整宿主机监听时用 AI_BIND_ADDRESS / AI_PORT。
可在服务器目录的 .env 中设置 AI_API_KEY，调用时带 Authorization: Bearer 对应值。

## 请求格式

GET /healthz：预热完成后返回 ready、CPU 线程数、进程历史峰值内存和模型校验值。
GET /docs：HTTP 接口结构和在线测试入口。
POST /v1/decide：提交原始发牌和完整历史，返回指定座位的下一手完整动作。

点数编码：3..14 为 3..A，17 为 2，20 小王，30 大王；不区分花色。
原始发牌为 first/second/third 各 17 张，bottom 3 张，必须恰好组成完整 54 张牌。
pure 模式固定 seat 0 为地主，模型内部自动把底牌加给地主；请求中不要先加底牌。
bid123 从 seat 0 开始叫分；full 还包含加倍。

```json
{
  "request_id": "table-1-turn-0",
  "state_version": 0,
  "seat": 0,
  "mode": "pure",
  "deal": {
    "first": [3,3,3,3,4,4,4,4,5,5,5,5,6,6,6,6,7],
    "second": [7,7,7,8,8,8,8,9,9,9,9,10,10,10,10,11,11],
    "third": [11,11,12,12,12,12,13,13,13,13,14,14,14,14,17,17,17],
    "bottom": [17,20,30]
  },
  "history": []
}
```

下一次请求保留 deal，更新 seat / state_version，并把已经实际发生的动作依次加入 history：

```json
[{"seat":0,"action":[3]}, {"seat":1,"action":[]}]
```

以上 history 只是格式示例，必须替换为牌桌上实际发生的合法动作。
出牌返回点数列表，[] 为不出，叫分为 [0..3]，加倍为 [0] / [1]。
响应回传 request_id / state_version / seat，后端必须检查版本仍有效后再提交动作。
接口只供可信后端传入牌局数据，不能把所有人的原始手牌下发给游戏客户端。
模型仅为目标座位的观测做前向计算，其他座位的历史只同步公开动作。

## 性能和失败处理

单个进程共享一套权重，每次请求重建临时状态，返回后释放；没有无限增长的每桌 KV 缓存。
同一请求重复调用返回相同动作，历史中的目标座位动作会重建其时序缓存。
这种无状态接口便于重试和恢复，但长历史重放会增加延迟；performance.json 包括这部分耗时。
生产容量验证后可再考虑有容量上限的按座位缓存。

忙时返回 503，超出内部总预算 5 秒返回 504，不无限排队；无效历史返回 422，
非当前行动座位或已结束牌局返回 409。后端应在自己的更短截止时间内回退现有规则 AI。
内部截止不是已经达到的线上响应指标，CI 数据也不是并发容量或胜率测评。

本包仅部署独立 AI 服务，现有 Node.js 后端需要后续适配调用。动态发牌和难度调节尚未包含。

## 升级与停止

```sh
gzip -dc hyperdou-cpu-linux-amd64.tar.gz | docker load
docker compose up -d --force-recreate
docker compose down
```

权重来源 ysyms/HyperDou，固定版本和 SHA-256 记录在镜像 /opt/models/model-manifest.json。
上游 MIT LICENSE 保留在 /opt/hyperdou/LICENSE。每个发布包同时附带源码提交号和镜像 ID。
