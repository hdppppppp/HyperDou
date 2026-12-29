预训练 HyperDou-Net v1.0 的 Linux x86-64 CPU 推理服务。无需训练或在服务器编译 Rust。

下载 `hyperdou-cpu-linux-amd64.tar.gz`、`compose.yaml`、`SERVER_README.md` 和 `SHA256SUMS`。
权重包含在镜像内，启动时不访问 Hugging Face。镜像导入后可离线运行。

```sh
gzip -dc hyperdou-cpu-linux-amd64.tar.gz | docker load
docker compose up -d
curl http://127.0.0.1:8000/healthz
```

发布前必须通过 Rust 单元测试、离线 Python 接口测试、上游隐藏信息隔离检查，
以及 2 CPU / 2 GiB / 禁用 swap 限制下的六局 HTTP 自对弈。
详细延迟、CPU 型号、进程峰值内存见 `performance.json`。
这是 CI 容器测试数据，不代表同配置整台服务器的并发承载或相对其他模型的牌力结论。

默认接口只映射到服务器本机 127.0.0.1。适合由可信后端调用，尚未自动接入现有游戏后端。
本版本仅交付原始预训练模型的 CPU 出牌/叫分/加倍推理，不包含动态发牌和难度调节。
上游代码及权重版权声明保留，许可证 MIT。
