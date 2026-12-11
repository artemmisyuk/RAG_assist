import os
from config import DATASET_PATH
from langchain_community.document_loaders import (
    DirectoryLoader,
    Docx2txtLoader,
    PyPDFLoader,
    UnstructuredExcelLoader,
)

loaders = {
    ".docx": Docx2txtLoader,
    ".pdf": PyPDFLoader,
    ".xlsx": UnstructuredExcelLoader,
    ".xls": UnstructuredExcelLoader,
}

def load_documents() -> list:
    documents = []
    if os.path.exists(DATASET_PATH):
        for ext, loader_cls in loaders.items():
            try:
                loader = DirectoryLoader(
                    DATASET_PATH,
                    glob=f"**/*{ext}",
                    loader_cls=loader_cls,
                    show_progress=True,
                    use_multithreading=False
                )
                loaded_docs = loader.load()
                documents.extend(loaded_docs)
                print(f"Загружено файлов формата {ext}: {len(loaded_docs)}")
            except Exception as e:
                print(f"Ошибка загрузки формата {ext}: {e}")
    print(f"Всего загружено документов: {len(documents)}")
    return documents

# При импорте модуля сразу загружаем документы
documents = load_documents()

