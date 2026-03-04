problem: let llms read web pages without unnecessarily polluting the context window

given: an html file

approaches:
1. heuristics, e.g. readability.js
2. prettified html (e.g. strip script/style tags)
3. html to md with llm
4. ocr on screenshot


### heuristics

can preprocess with readability or defuddle. can use turndown or unified to convert to markdown

best option seems defuddle + turndown

### prettified html

basically just run readability/defuddle without turndown. >2x more tokens in one of one tests

### html to md with llm

local models are too slow. could use cerebras/groq

### ocr on screenshot

misses context of links. can restore that by also providing preprocessed html

## tests

- in/a.html - dom from https://developer.apple.com/documentation/speech/speechtranscriber
- top 10 sites on hacker news front page

on https://x.com/theonejvo/status/2028499852188107256:
- trafilatura is a tad aggressive, but i think this is configurable
- unified is very good
- defuddle + turndown is very good
- html2text and markdownify are solid
- readability loses important content for no real gain
- turndown alone leaves large garbage lines, but we can clean these ourselves
- I'm pretty confident cloudflare's browser-rendering/markdown api is just wrapping html2text with a variety of non-default options

<!--
test links, selected from top 5 exa results for '"deployed" "20k" cloud bill openai employee claw clawbot':
https://smarterarticles.co.uk/the-openclaw-warning-from-viral-sensation-to-security-nightmare
https://www.theneuron.ai/explainer-articles/openai-hires-openclaw-peter-steinberger-personal-agents/
https://coincentral.com/openai-hires-openclaw-creator-peter-steinberger-for-ai-agent-development/
https://lexfridman.com/peter-steinberger-transcript
https://www.thenovtech.com/p/forget-chatgpt-the-real-ai-war-is
-->
