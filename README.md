# PDFR

Локальный поиск по презентациям в PDF и ответы по найденным слайдам. Индекс строится в SQLite FTS5, ответы генерируются через LM Studio на `127.0.0.1:1234`. Нужны Python 3.10+ и SQLite с FTS5.

## Запуск в PowerShell

Выполняй команды из корня репозитория.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -X utf8 -m rag1 ingest 'C:\путь\документ.pdf'
.\.venv\Scripts\python.exe -X utf8 -m rag1 search 'Какой срок подачи заявки?'
.\.venv\Scripts\python.exe -X utf8 -m rag1 ask 'Какой срок подачи заявки?' --model 'идентификатор-модели'
```

В `ingest` можно передать папку. Команда рекурсивно обработает PDF и запишет индекс в `data/index.sqlite3`. Для другого индекса есть `--db`. Команда `search` показывает фрагменты в порядке релевантности BM25. `ask` отправляет найденные фрагменты локальной модели. Для `ask` запусти местный сервер LM Studio и укажи идентификатор загруженной модели. Если сервер требует авторизацию, задай `RAG1_LM_STUDIO_TOKEN` в окружении.

## Локальная проверка без файла базы

Запусти в отдельном окне PowerShell. Программа спросит путь к папке или PDF, затем предложит вводить вопросы. Путь и вопросы вводятся внутри программы и не попадают в историю команд PowerShell. Пустая строка в поле вопроса завершает сеанс.

```powershell
.\.venv\Scripts\python.exe -X utf8 -m rag1 trial
```

`trial` хранит индекс только в памяти процесса. По умолчанию доступен BM25 без LM Studio. Чтобы проверить эмбеддинги, подготовь локальный LM Studio по инструкции ниже и добавь `--mode dense`. Если нужен ответ модели, добавь `--model` с идентификатором локальной модели генерации. Эти опции используют `127.0.0.1:1234`. Ввод, переданный модели, может отображаться в журналах LM Studio. [Журналы LM Studio](https://lmstudio.ai/docs/cli/serve/log-stream)

## Векторный поиск

Для проверки на папке `ML` можно создать отдельный индекс. Сервер LM Studio должен слушать `127.0.0.1:1234` и обслуживать локальную модель Qwen3 Embedding. Команда `lms load` использует уже скачанную модель.

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[dense]'
lms server start --bind 127.0.0.1 --port 1234
lms load text-embedding-qwen3-embedding-0.6b --gpu off

$ml = Join-Path ([Environment]::GetFolderPath('DesktopDirectory')) 'ML'
$db = 'data/ml-test.sqlite3'
.\.venv\Scripts\python.exe -X utf8 -m rag1 ingest $ml --db $db
.\.venv\Scripts\python.exe -X utf8 -m rag1 embed --db $db
.\.venv\Scripts\python.exe -X utf8 -m rag1 search 'Вопрос по презентации' --mode dense --db $db
```

`embed` вычисляет недостающие эмбеддинги пачками и сразу сохраняет обработанные пачки. После обновления PDF запусти `embed` повторно. Оба режима используют одни и те же чанки. Для сравнения по словам используй `--mode lexical`. Опция `--mode dense` также работает с `ask`. Если модель Qwen3 Embedding загружена под другим идентификатором, укажи одинаковый `--embedding-model` в `embed`, `search` и `ask`.

Эмбеддинги хранятся в том же SQLite-индексе. По запросу NumPy сравнивает его вектор со всеми сохранёнными векторами и ранжирует чанки по косинусному сходству. Эмбеддер и модель генерации получают текст через локальный адрес LM Studio.

## Гибридный поиск и локальный реранкер

Режим `--mode hybrid` доступен в `search`, `ask` и `trial`. Он берёт по `--candidates` (по умолчанию `10`, либо `max(candidates, limit)`) кандидатов от BM25 и от dense, объединяет их по `chunk_id` без RRF и без смешивания исходных оценок, а затем переранжирует одним локальным cross-encoder на ONNX Runtime (с автоматическим откатом на CPU).

- Выбранная модель по умолчанию: `jinaai/jina-reranker-v2-base-multilingual` (278M параметров, 1K контекст, поддержка русского и других языков через `fastembed` + `onnxruntime` без PyTorch).
- При необходимости можно указать другую поддерживаемую `fastembed` модель через `--rerank-model`, например `BAAI/bge-reranker-v2-m3-int8` или `BAAI/bge-reranker-v2-m3`.
- Веса загружаются локально с Hugging Face один раз и кэшируются в `%USERPROFILE%\.cache\fastembed` (переопределяется через `FASTEMBED_CACHE_PATH`).

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[hybrid]'
lms server start --bind 127.0.0.1 --port 1234
lms load text-embedding-qwen3-embedding-0.6b --gpu off

$ml = Join-Path ([Environment]::GetFolderPath('DesktopDirectory')) 'ML'
$db = 'data/ml-test.sqlite3'
.\.venv\Scripts\python.exe -X utf8 -m rag1 ingest $ml --db $db
.\.venv\Scripts\python.exe -X utf8 -m rag1 embed --db $db
.\.venv\Scripts\python.exe -X utf8 -m rag1 search 'Вопрос по презентации' --mode hybrid --limit 7 --candidates 10 --db $db
.\.venv\Scripts\python.exe -X utf8 -m rag1 ask 'Вопрос по презентации' --mode hybrid --model 'qwen3.8-9b-distill-uncensored-heretic' --limit 7 --db $db
.\.venv\Scripts\python.exe -X utf8 -m rag1 trial --mode hybrid --limit 7
.\.venv\Scripts\python.exe -X utf8 -m rag1 trial --mode hybrid --limit 7 --model 'qwen3.8-9b-distill-uncensored-heretic'
```

В `trial --mode hybrid` индекс и эмбеддинги строятся только в памяти (`:memory:`), а загруженный реранкер переиспользуется между вопросами сеанса. Для запуска опционального живого теста реранкера по локальному кэшу задай `RAG1_RUN_LIVE_RERANKER_TEST=1`.

## Локальный браузерный интерфейс (FastAPI)

На `http://127.0.0.1:8000/` открывается чат, на `http://127.0.0.1:8000/admin` — управление индексом, мониторинг этапов и проверка ответов. Запуск с `--open` открывает админку. Введите путь к PDF или папке в админке и запустите индексацию. Новый индекс заменяет предыдущий после успешной сборки. Кнопка «Остановить индексацию» завершает работу после текущей страницы, операции OCR или пакета эмбеддингов и сохраняет активный индекс.

Все вкладки используют один индекс. Сервер сохраняет его в `%LOCALAPPDATA%\RAG\index.sqlite3` и восстанавливает при запуске. Свой путь можно задать через `RAG1_INDEX_FILE`. Переписка хранится в текущей вкладке.

Интерфейс использует Vue 3. Браузер получает сборку Vue и её лицензию из локального файла `rag1/static/vue.global.prod.js`. Для запуска не нужны Node.js и CDN.

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[hybrid,web]'
.\.venv\Scripts\python.exe -X utf8 -m rag1 web --open
```

После установки `.[hybrid,web]` можно запускать приложение двойным кликом по `RAG-1.cmd` из любой папки: он поднимет локальный сервер на `127.0.0.1:8000` и откроет браузер. Для режима `hybrid` LM Studio должен слушать `127.0.0.1:1234` с моделями `text-embedding-qwen3-embedding-0.6b` и `qwen3.8-9b-distill-uncensored-heretic`. По умолчанию веб-чат запрашивает до `10` кандидатных фрагментов (из пула по `20` от BM25 и dense), собирает контекст с бюджетом `12000` символов (под окно модели `8192` токенов с запасом под `4096` токенов генерации; настраивается через `RAG1_CONTEXT_CHARS`), а также штрафует фрагменты с фразой `"Вопросы рубежного контроля"` (`-10.0` к оценке, не удаляя их полностью; настраивается через `RAG1_DEMOTE_PHRASES` через `;` и `RAG1_DEMOTE_PENALTY` или поле `demote_phrases` в `/api/ask`, и флаг `--demote` в CLI). Таймаут ожидания/чтения LM Studio по умолчанию `120` секунд (переопределяется через `RAG1_CHAT_TIMEOUT`); увеличение таймаута лишь предотвращает преждевременный обрыв сокета и не ускоряет саму генерацию модели.

### Доступ для друзей

Сервер RAG слушает loopback. Для удалённого доступа направьте приватный HTTPS-прокси на `http://127.0.0.1:8000` с сохранением внешнего заголовка `Host` и отключённой буферизацией SSE.

- В `RAG1_PUBLIC_HOST` укажите внешнее имя прокси без схемы и пути. Добавьте порт, если он указан во внешнем адресе.
- В `RAG1_USER_PASSWORD` задайте общий пароль для друзей, а в `RAG1_ADMIN_PASSWORD` — отдельный пароль администратора.
- Запустите RAG с этими переменными. Друзья открывают внешний HTTPS-адрес и входят с именем `user`. Вы открываете локальный `/admin` и входите с именем `admin`.

Админка и изменение индекса доступны через локальный адрес. Внешний HTTPS-адрес обслуживает чат и статус LM Studio.

## Локальный OCR (сканы и изображения на слайдах)

По умолчанию OCR выключен. Его можно включить явно при индексации (`--ocr` в `ingest`/`trial`, либо `ocr: true` в `POST /api/index`): OCR выполняется **только во время индексации** и **только на страницах с растровыми изображениями** (включая inline `BI..EI`), не дублируя нативный текст и не затрагивая обычные текстовые страницы.

- **Быстрый путь по умолчанию на Windows (встроенный PyMuPDF + Tesseract)**: движок уже встроен в PyMuPDF, достаточно без прав администратора положить `rus.traineddata` и `eng.traineddata` из `tessdata_fast` 4.1.0 в `data\tessdata` (автообнаруживается автоматически; для своего каталога можно задать `TESSDATA_PREFIX`):

```powershell
New-Item -ItemType Directory -Force data\tessdata | Out-Null
Invoke-WebRequest 'https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/rus.traineddata' -OutFile 'data\tessdata\rus.traineddata'
Invoke-WebRequest 'https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/eng.traineddata' -OutFile 'data\tessdata\eng.traineddata'
```

- **Fallback на RapidOCR (без tessdata)**: если `data\tessdata` и `TESSDATA_PREFIX` не заданы, можно установить `.[ocr]`:

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[hybrid,web,ocr]'
.\.venv\Scripts\python.exe -X utf8 -m rag1 ingest 'C:\путь\папка' --ocr
.\.venv\Scripts\python.exe -X utf8 -m rag1 trial --mode hybrid --ocr
```

Если не найдены ни `rus.traineddata`/`eng.traineddata`, ни `rapidocr`, программа завершится с подсказкой по настройке и не затрёт предыдущий индекс.

## Как устроен индекс

- PyMuPDF извлекает текст по страницам. Страницы нумеруются с единицы, как в просмотрщике PDF по порядку страниц.
- Каждая страница разбивается на фрагменты до 220 слов с перекрытием в 30 слов. SQLite хранит путь к файлу, страницу, номер фрагмента и текст. FTS5 индексирует текст для лексического поиска.
- SHA-256 позволяет пропустить неизменившийся PDF. Обновление файла по тому же пути заменяет его фрагменты одной транзакцией. Если обработка нового файла завершилась ошибкой, в индексе остаётся последняя успешно обработанная версия.
- `Pages without text` показывает страницы, для которых извлечение не вернуло текста. Отсканированным страницам может понадобиться OCR. Перенос или удаление PDF на диске не удаляет его старую запись из индекса.

Тесты создают временные PDF и индекс.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
