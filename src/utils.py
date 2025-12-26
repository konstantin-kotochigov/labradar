def dict_to_markdown(data, level=0):
    """Рекурсивно превращает словарь/список в Markdown-строку."""
    lines = []
    indent = "  " * level
    if isinstance(data, dict):
        for key, value in data.items():
            formatted_key = f"{indent}- **{key.capitalize()}**:"
            if isinstance(value, (dict, list)):
                lines.append(formatted_key)
                lines.append(dict_to_markdown(value, level + 1))
            else:
                lines.append(f"{formatted_key} {value}")
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, (dict, list)):
                lines.append(dict_to_markdown(item, level))
            else:
                lines.append(f"{indent}- {item}")
    else:
        return f"{indent}- {data}"
    return "\n".join(lines)
