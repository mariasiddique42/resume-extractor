import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from pypdf import PdfReader
from dotenv import load_dotenv


load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

# Gemini Model
model = ChatGoogleGenerativeAI(
    model="gemini-3-flash-preview",
    temperature=0,

)


class Resume(BaseModel):
    name: str = Field(description="Full name of the person")
    phone: str = Field(description="Phone number of the person")
    address: str = Field(description="Address of the person")
    projects: str = Field(description="Projects mentioned in the resume")
    Certifications: str=Field(description="Certifications mentioned in the resume")


structured_model = model.with_structured_output(Resume)


# Prompt Template
template = """
Extract the following information from the resume:

- name
- phone number
- address
- projects
- skills
- Certifications

Resume text:
{text}
"""

prompt_template = ChatPromptTemplate.from_template(template)



# -------- Streamlit UI --------
st.title("AI Resume Extractor")


uploaded_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])


if uploaded_file:

    # Read PDF
    reader = PdfReader(uploaded_file)

    resume_text = ""

    for page in reader.pages:
        resume_text += page.extract_text()

    st.success("Resume uploaded successfully!")


    if st.button("Extract Information"):

        messages = prompt_template.format_messages(text=resume_text)

        result = structured_model.invoke(messages)

        st.subheader("Extracted Information")

        st.write("Name:", result.name)
        st.write("Phone:", result.phone)
        st.write("Address:", result.address)
        st.write("Projects:", result.projects)
        st.write("Certifications:", result.Certifications)