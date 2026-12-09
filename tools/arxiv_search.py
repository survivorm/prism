#!/usr/bin/env python3
"""Диск-онли поиск по arXiv API (официальный export.arxiv.org, лиценза arXiv permissive).
Использование: python tools/arxiv_search.py "<запрос>" [max]
Печатает: id | дата | название | первая строка аннотации. Нужен для того, чтобы ссылки в
докладах были извлекаемы, а не припомнены (AGENTS 11b)."""
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

NS = {"a": "http://www.w3.org/2005/Atom"}


def q(query, n=8):
    url = ("https://export.arxiv.org/api/query?search_query="
           + urllib.parse.quote(query)
           + f"&start=0&max_results={n}&sortBy=relevance&sortOrder=descending")
    with urllib.request.urlopen(url, timeout=45) as r:
        root = ET.fromstring(r.read())
    out = []
    for e in root.findall("a:entry", NS):
        eid = e.findtext("a:id", "", NS).rsplit("/", 1)[-1]
        pub = e.findtext("a:published", "", NS)[:10]
        title = " ".join(e.findtext("a:title", "", NS).split())
        summ = " ".join(e.findtext("a:summary", "", NS).split())[:260]
        out.append((eid, pub, title, summ))
    return out


if __name__ == "__main__":
    query = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    for eid, pub, title, summ in q(query, n):
        print(f"{eid} | {pub} | {title}\n    {summ}")
