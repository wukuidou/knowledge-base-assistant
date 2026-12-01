# Python 并发编程与 FastAPI 工程要点

## 1. GIL 与并发模型选型

CPython 解释器中的 **GIL（Global Interpreter Lock，全局解释器锁）** 保证同一时刻只有一个线程执行 Python 字节码：

- **CPU 密集型任务**（如数值计算、图像处理、加密哈希）：多线程受限于 GIL 无法利用多核 CPU，应优先选择 `multiprocessing` 多进程或调用释放 GIL 的 C/Rust 扩展。
- **I/O 密集型任务**（如网络请求、磁盘读写、数据库与大模型 API 调用）：等待 I/O 时线程会释放 GIL，可以使用 `threading` 多线程或 `asyncio` 协程实现高并发。

## 2. asyncio 事件循环与阻塞隔离

`asyncio` 基于单线程事件循环调度协程。如果在 `async def` 协程中直接调用同步阻塞函数（例如同步文件解析、阻塞式向量库写入或 CPU 密集型分词），会阻塞整个事件循环，导致其他并发请求全部卡顿。

正确做法是使用 `asyncio.to_thread(sync_func, *args)` 或线程池执行器将阻塞调用卸载到工作线程，从而保持事件循环响应能力。

## 3. 线程安全：Lock 与 RLock

当多线程共享内存状态（例如会话缓存字典或内存 BM25 索引）时，需要加锁保护临界区。

- **Lock（互斥锁）**：不可重入；同一线程如果已经持有锁并再次请求 `acquire()`，会发生死锁。
- **RLock（可重入锁）**：允许同一个线程多次嵌套获取同一把锁，内部维护重入计数，需要成对释放相同次数。当外层公共方法调用同样需要加锁的内部辅助方法时，`RLock` 能有效避免自死锁。

## 4. FastAPI 生命周期管理：lifespan

FastAPI 早期通过 `@app.on_event("startup")` 和 `@app.on_event("shutdown")` 注册启停钩子，但该接口已被官方标记为弃用（deprecated）。

推荐改用 `@asynccontextmanager async def lifespan(app: FastAPI)` 统一管理资源初始化与清理：`yield` 之前执行启动逻辑（如加载索引），`yield` 之后执行优雅关闭逻辑（如释放数据库连接与 ChromaDB 句柄），结构更清晰且与 ASGI 规范一致。

## 5. SSE（Server-Sent Events）流式输出

在大模型问答与 Agent 工具调用场景中，用户更关注首字延迟（TTFT）。相比双向通信的 WebSocket，**SSE（`text/event-stream`）** 具有以下工程优势：

- 基于标准 HTTP/1.1 或 HTTP/2，天然兼容反向代理、鉴权中间件与流式 `StreamingResponse`；
- 协议格式极简（`event: <name>\ndata: <json>\n\n`），非常适合服务端单向推送思考状态、工具调用轨迹与增量 token；
- 无需维护复杂的全双工心跳与连接状态机。
