from docling.document_converter import DocumentConverter
import os


converter = DocumentConverter()

input_folder = "../raw"
output_folder = "../processed"


os.makedirs(output_folder, exist_ok=True)


for filename in os.listdir(input_folder):

    if filename.endswith(".pdf"):

        print("Processing:", filename)

        pdf_path = os.path.join(
            input_folder,
            filename
        )

        result = converter.convert(pdf_path)

        text = result.document.export_to_markdown()


        output_name = filename.replace(
            ".pdf",
            ".md"
        )


        with open(
            os.path.join(output_folder, output_name),
            "w",
            encoding="utf-8"
        ) as f:
            f.write(text)


        print("Saved:", output_name)


print("Finished")