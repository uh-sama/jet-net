import re
import os

def sanitize_name(name: str) -> str:
    """Sanitize and format filename/index name."""
    return re.sub(r'\W+', '', name.strip())    