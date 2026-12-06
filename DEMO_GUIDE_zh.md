# 本地 Truecasing 网页演示

请在一个新下载/新克隆的项目文件夹运行，不要覆盖保存原模型的历史目录。

## 1. 安装

推荐使用已验证的 Python 3.14.0。从仓库根目录运行：

~~~bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-followup.txt
~~~

## 2. 准备 train/dev 并训练演示模型

~~~bash
python src/prepare_train_dev.py
python src/ablation.py --output-dir results/reproduced/ablation
~~~

数据来自仓库 dataset/。准备脚本只读取 train/dev，并核对原预处理文件的哈希。
权重写在本地 models/ablation/；新的结果表放 results/reproduced/ablation/，不覆盖公开历史结果。

## 3. 启动网页

~~~bash
python src/demo_server.py
~~~

浏览器打开 http://127.0.0.1:8765 。终端运行期间网页才能请求模型；结束演示后按 Ctrl+C。

不要直接双击 web/index.html。出现 Failed to fetch 时，先检查服务终端是否仍在运行、网址和端口是否正确。

## 4. 演示与解释

输入 i visited new york on monday.，选择 Context + characters (C)，点击 Restore capitalization。
网页显示输入、恢复结果和大小写变化高亮。
演示使用简单分词；正式实验使用 gold UD tokenization，因此两者不是完全相同的输入条件。
网页的 dev 数字来自保存的实验表，不是用户刚输入句子的准确率。
未生成权重的模型会禁用；没有模型时仍能使用无需数据的 baseline。

可选命令行演示：

~~~bash
python src/truecase.py --model models/ablation/context_char.joblib "i visited new york on monday."
~~~

需要换端口时运行 python src/demo_server.py --port 8766。
