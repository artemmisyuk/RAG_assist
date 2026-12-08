from langchain_community.document_loaders import Docx2txtLoader

# Укажите путь к вашему PDF-файлу
docx_path = "dogovor_arendy.docx"
loader = Docx2txtLoader(docx_path)
documents = loader.load()

print(f"Загружено страниц: {len(documents)}")
# documents — это список объектов Document, по одному на страницу.