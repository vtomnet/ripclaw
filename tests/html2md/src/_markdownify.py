import sys
from markdownify import markdownify as md

html = sys.stdin.read()
result = md(html)
print(result)
