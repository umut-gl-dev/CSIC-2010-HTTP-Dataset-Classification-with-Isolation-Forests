import re

from urllib.parse import urlparse, parse_qs
from email.parser import Parser

def parse_http_request(file_path):
    with open(file_path, "r", encoding="latin-1") as f:
        content = f.read()

    pattern = (
        r"(?m)^(?:GET|POST|PUT|DELETE|HEAD|OPTIONS|PATCH)"
        r"\s+\S+\s+HTTP/\d\.\d"
    )

    matches = list(re.finditer(pattern, content))
    requests = []

    for i, match in enumerate(matches):
        start = match.start()
        end = (
            matches[i+1].start()
            if i + 1 < len(matches)
            else len(content)
        )

        raw_request = content[start:end].strip()

        parts = re.split(
            r"\r?\n\r?\n",
            raw_request,
            maxsplit=1
        )

        header_section = parts[0]
        body = parts[1].strip() if len(parts) > 1 else ""

        lines = header_section.splitlines()

        request_line = lines[0]

        method, url, protocol = request_line.split(" ", 2)

        headers = Parser().parsestr(
            "\n".join(lines[1:])
        )

        parsed_url = urlparse(url)

        query_params = parse_qs(
            parsed_url.query,
            keep_blank_values=True
        )

        body_params = parse_qs(
            body,
            keep_blank_values=True
        )

        all_params = {
            **query_params,
            **body_params,
        }

        request = {
            "method": method,
            "url": url,
            "path": parsed_url.path,
            # Tekrar urlparse() çağrısını önlemek için query string doğrudan eklenir
            "query": parsed_url.query,
            "protocol": protocol,
            "host": headers.get("Host"),
            "user_agent": headers.get("User-Agent"),
            "cookie": headers.get("Cookie"),
            "content_type": headers.get("Content-Type"),
            "content_length": headers.get("Content-Length"),
            "header_count": len(headers),
            "body": body,
            "body_length": len(body),
            "query_params": query_params,
            "body_params": body_params,
            "all_params": all_params,
            "parameter_count": (
                len(query_params) + len(body_params)
            ),
            "raw_request": raw_request,
        }

        requests.append(request)

    return requests