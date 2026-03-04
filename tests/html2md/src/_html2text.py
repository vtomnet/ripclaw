import sys
from html2text import html2text

html = sys.stdin.read()
result = html2text(html)
print(result)
