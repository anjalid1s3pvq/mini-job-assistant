from typing import List
from pydantic import BaseModel
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from langchain.output_parsers import PydanticOutputParser
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv
load_dotenv()
# -------------------------------
# 🔹 Initialize Model (Gemini Free)
# -------------------------------


llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.3,
    
api_key=os.getenv("GROQ_API_KEY")
)

# -------------------------------
# 🔹 Feature 1: Job Description Analyzer
# -------------------------------
class JobDetails(BaseModel):
    job_title: str
    required_skills: List[str]
    experience_required: int
    tools: List[str]
    soft_skills: List[str]

parser1 = PydanticOutputParser(pydantic_object=JobDetails)

prompt1 = PromptTemplate(
    template="""
Extract structured information from the job description.

{format_instructions}

Job Description:
{jd}
""",
    input_variables=["jd"],
    partial_variables={"format_instructions": parser1.get_format_instructions()}
)

chain1 = prompt1 | llm | parser1

# -------------------------------
# 🔹 Feature 2: Resume Suggestions
# -------------------------------
class ResumeSuggestions(BaseModel):
    missing_skills: List[str]
    improvement_points: List[str]
    overall_fit_summary: str

parser2 = PydanticOutputParser(pydantic_object=ResumeSuggestions)

prompt2 = PromptTemplate(
    template="""
Compare the candidate resume with job details and give suggestions.

{format_instructions}

Job Details:
{job_details}

Candidate Resume:
{resume}
""",
    input_variables=["job_details", "resume"],
    partial_variables={"format_instructions": parser2.get_format_instructions()}
)

chain2 = prompt2 | llm | parser2

# -------------------------------
# 🔹 Feature 3: Cover Letter Generator
# -------------------------------
parser3 = StrOutputParser()

prompt3 = PromptTemplate(
    template="""
Write a professional cover letter based on:

Job Details:
{job_details}

Candidate Resume:
{resume}

Keep it concise and formal.
""",
    input_variables=["job_details", "resume"]
)

chain3 = prompt3 | llm | parser3

# -------------------------------
# 🔹 Test Input
# -------------------------------
job_description = """
We are hiring a Python Developer with 2+ years experience.
Skills: Python, Machine Learning, SQL
Tools: TensorFlow, Pandas
Soft skills: Communication, teamwork
"""

resume = """
I know Python and SQL. I have worked on small ML projects using Pandas.
"""

# -------------------------------
# 🔹 Run Feature 1
# -------------------------------
job_details = chain1.invoke({"jd": job_description})
print("\n🔹 Job Details:\n", job_details)

# -------------------------------
# 🔹 Run Feature 2
# -------------------------------
suggestions = chain2.invoke({
    "job_details": job_details,
    "resume": resume
})
print("\n🔹 Resume Suggestions:\n", suggestions)

# -------------------------------
# 🔹 Run Feature 3
# -------------------------------
cover_letter = chain3.invoke({
    "job_details": job_details,
    "resume": resume
})
print("\n🔹 Cover Letter:\n", cover_letter)