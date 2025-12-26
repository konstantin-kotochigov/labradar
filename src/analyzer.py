import os
import arxiv
import httpx
import markdown
from bs4 import BeautifulSoup
from datetime import datetime
from itertools import islice
from jinja2 import Environment, FileSystemLoader
from huggingface_hub import list_daily_papers
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from dotenv import load_dotenv

# Импортируем функцию из utils.py
from utils import dict_to_markdown

# Загружаем переменные из .env
load_dotenv()

class DailyPaperAnalyzer:
    def __init__(self, model_provider="openai", model_name="gpt-4o-mini", prompt_path="prompts/system_prompt.txt", limit=10):
        """
        limit: максимальное кол-во статей для обработки (по умолчанию 10)
        """
        if model_provider == "openai":
            self.llm = ChatOpenAI(model=model_name, temperature=0)
        elif model_provider == "google":
            self.llm = ChatGoogleGenerativeAI(model=model_name, temperature=0)

        self.target_date = datetime.now().strftime("%Y-%m-%d")
        self.process_full_text = False
        self.limit = limit
        
        self.raw_papers = []      
        self.processed_data = []  
        self.domains = set()
        self.top_orgs = ['meta', 'microsoft', 'google', 'deepmind', 'openai', 'nvidia', 'mit', 'stanford', 'apple', 'amazon']
        
        # Загрузка промпта
        if os.path.exists(prompt_path):
            with open(prompt_path, "r", encoding="utf-8") as f:
                prompt_template_text = f.read()
        else:
            raise FileNotFoundError(f"Файл промпта не найден: {prompt_path}")

        self.parser = JsonOutputParser()
        self.prompt = ChatPromptTemplate.from_template(prompt_template_text)
        self.chain = self.prompt | self.llm | self.parser

    def get_papers(self):
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Сбор топ-{self.limit} статей с HF за {self.target_date}...")
        try:
            gen = list_daily_papers(date=self.target_date)
            self.raw_papers = list(islice(gen, self.limit))
            return self.raw_papers
        except Exception as e:
            print(f"Ошибка при работе с HF API: {e}")
            return []

    def get_paper_metadata(self, arxiv_id):
        try:
            search = arxiv.Search(id_list=[arxiv_id])
            paper = next(search.results())
            authors_str = ", ".join([a.name for a in paper.authors]).lower()
            is_top_tier = any(org in authors_str for org in self.top_orgs)
            return {
                "abstract": paper.summary,
                "authors": [a.name for a in paper.authors],
                "is_top_tier": is_top_tier
            }
        except Exception:
            return None

    def get_full_text_html(self, arxiv_id):
        url = f"https://arxiv.org/html/{arxiv_id}"
        try:
            response = httpx.get(url, follow_redirects=True, timeout=15.0)
            if response.status_code == 200:
                soup = BeautifulSoup(response.text, 'html.parser')
                for tag in soup(['script', 'style', 'nav', 'header', 'footer']):
                    tag.decompose()
                return soup.get_text(separator=' ', strip=True)[:25000]
            return None
        except Exception:
            return None

    def build_page(self):
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Генерация HTML страницы...")
        
        env = Environment(loader=FileSystemLoader('templates'))
        try:
            template = env.get_template('template1.html')
            output = template.render(
                papers=self.processed_data,
                domains=sorted(list(self.domains)),
                date=self.target_date
            )
            with open("index.html", "w", encoding="utf-8") as f:
                f.write(output)
            print("Успех: файл index.html обновлен.")
        except Exception as e:
            print(f"Ошибка Jinja2: {e}")

    def run(self, language="Russian"):
        self.get_papers()
        
        for paper in self.raw_papers:
            print(f"Обработка статьи: {paper.title[:60]}...")
            meta = self.get_paper_metadata(paper.id)
            if not meta:
                continue

            content = self.get_full_text_html(paper.id) if self.process_full_text else meta['abstract']
            if not content:
                content = meta['abstract']
            
            try:
                analysis = self.chain.invoke({"title": paper.title, "content": content, "language": language})
                
                summary_raw = analysis.get('summary', '')
                md_text = dict_to_markdown(summary_raw) if isinstance(summary_raw, (dict, list)) else str(summary_raw)
                
                self.processed_data.append({
                    "title": paper.title,
                    "url": f"https://huggingface.co/papers/{paper.id}",
                    "summary": markdown.markdown(md_text),
                    "domain": analysis['domain'],
                    "authors": ", ".join(meta['authors'][:5]),
                    "is_top_tier": meta['is_top_tier']
                })
                self.domains.add(analysis['domain'])
            except Exception as e:
                print(f"Пропуск статьи '{paper.title}' из-за ошибки анализа: {e}")
        
        self.build_page()

if __name__ == "__main__":
    analyzer = DailyPaperAnalyzer(limit=10)
    analyzer.run(language="English")
