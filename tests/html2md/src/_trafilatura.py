import sys
from trafilatura import extract

html = sys.stdin.read()
result = extract(html, output_format='markdown')
print(result)
