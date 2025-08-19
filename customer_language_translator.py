import os
from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv())
openai_api_key = os.environ["OPENAI_API_KEY"]

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from fastapi import FastAPI, HTTPException, Body
from typing import Dict

llm = ChatOpenAI(model="gpt-4o-mini")

system_prompt = (
    "Translate the following text into {language}."
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("user", "{text}"),
    ]
)


chain = prompt | llm | StrOutputParser()

app = FastAPI(
    title="simpleTransaltor",
    version="2.0",
    description="A Translation API where you an use any language."
)

@app.post("/translate")
def translate(
    text : str = Body(..., embed=True),
    language : str = Body(..., embed=True),
) -> Dict[str, str]:
    """ 
    Translate text into the provided language by user.
    Example: {"text": "good morning", "language": "german"}"""
    
    try:
        translated = chain.invoke({"text": text, "language": language})
        return {
            "original_text": text,
            "translated_text": translated,
            "translated_language": language
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="localhost", port=800)
