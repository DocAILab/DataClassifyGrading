# 免训练基线

[返回逐文件索引](README.md) · 本页共 2 个文件。

## research/NOTRAIN-B

| 文件 | 作用 |
| --- | --- |
| [finalize.py](../../research/NOTRAIN-B/finalize.py) | 在运行结束后汇总已有产物，核对并输出实验结果。<br>Independently audit all receipts and write the completed experiment report.<br><code>main</code> |
| [run.py](../../research/NOTRAIN-B/run.py) | 解析命令行参数，启动当前目录对应的运行或评估任务。<br>Fixed CoreSkill validation: model Top-5 retrieval, then model Top-1 and grade.<br><code>put</code>, <code>read</code>, <code>digest</code>, <code>category_path</code>, <code>prepare</code>, <code>messages</code> |
