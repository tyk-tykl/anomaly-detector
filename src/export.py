import io


def to_xlsx(df):
    """Excel в память. xlsxwriter в разы быстрее openpyxl; если его нет - запасной вариант."""
    buf = io.BytesIO()
    try:
        import xlsxwriter  # noqa: F401
        engine = "xlsxwriter"
    except ImportError:
        engine = "openpyxl"
    df.to_excel(buf, index=False, engine=engine)
    return buf.getvalue()


def to_csv(df):
    """CSV в байтах (utf-8-sig, чтобы Excel правильно открыл кириллицу)."""
    return df.to_csv(index=False).encode("utf-8-sig")