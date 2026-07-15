from pypdf import PdfReader

reader = PdfReader("C:/Users/chedi/OneDrive/Desktop/geo-rag/data/13-Forets.pdf")

clean_text = ""

for page in reader.pages:
    text = page.extract_text()

    if text:
        text = text.replace("Imprimerie Officielle de la République Tunisienne", "")
        clean_text += text + "\n"

with open("clean_code_forestier.txt", "w", encoding="utf-8") as f:
    f.write(clean_text)