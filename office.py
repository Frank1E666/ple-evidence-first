"""Task-side deterministic renderers. Only data crosses from model to file writers."""
import math
import re
import textwrap


def label_key(value):
    return "".join(c for c in str(value).casefold() if c.isalnum())


def sheet_rows(book,payload):
    if len(book.sheetnames)==1 and (isinstance(payload,list)
            or isinstance(payload,dict) and set(payload)=={"rows"}):
        return {book.sheetnames[0]: payload if isinstance(payload,list) else payload["rows"]}
    if not isinstance(payload,dict):
        raise ValueError("Expected a mapping of sheets")
    sheets={}
    for name,rows in payload.items():
        matches=[s for s in book.sheetnames if label_key(name)==label_key(s)]
        if name in book.sheetnames:
            title=name
        elif len(matches)==1:
            title=matches[0]
        else:
            continue
        if title in sheets:
            raise ValueError("Conflicting sheet labels")
        sheets[title]=rows
    if not sheets:
        raise ValueError("No matching sheets")
    return sheets


def ordered_rows(rows,header):
    columns=list(map(label_key,header))
    for row in rows:
        if isinstance(row,dict):
            fields={label_key(k):v for k,v in row.items()}
            if (len(fields)!=len(row) or len(set(columns))!=len(header)
                    or "" in fields or not fields.keys()<=set(columns)):
                continue
            row=[fields.get(k) for k in columns]
        if isinstance(row,list) and 0<len(row)<=len(header) and row!=header:
            yield row


def placeholder(v):
    return isinstance(v,str) and v.startswith("<") and v.endswith(">")


def write_book(dest,template,payload):
    from openpyxl import load_workbook
    book=load_workbook(template,keep_links=False)
    changed=0
    try:
        sheets=sheet_rows(book,payload)
        for tab in book:
            rows=sheets.get(tab.title)
            if not isinstance(rows,list):
                continue
            header=[cell.value for cell in tab[1]]
            keys={}
            for n in range(2,tab.max_row+1):
                label=tab.cell(n,1).value
                if isinstance(label,str) and label and not placeholder(label):
                    keys[label]=n if label not in keys else None
            for n,row in enumerate(ordered_rows(rows,header),2):
                if keys:
                    if not isinstance(row[0],str) or not keys.get(row[0]):
                        continue
                    n=keys[row[0]]
                cells=tab[n]
                example=any(placeholder(c.value) for c in cells)
                edits=[]
                for cell,value in zip(cells,row):
                    if value is None or value=="" or cell.value==value:
                        continue
                    if not isinstance(value,(str,bool,int,float)):
                        break
                    old=cell.value
                    if old is not None and not placeholder(old):
                        choices=re.fullmatch(r"(\w+) or (\w+)",str(old),re.I) if example else None
                        if not choices or str(value).casefold() not in map(str.casefold,choices.groups()):
                            break
                    edits.append((cell,value))
                else:
                    for cell,value in edits:
                        cell.value=value
                        if isinstance(value,str):
                            cell.data_type="s"  # Force text, including formula-like strings.
                        changed+=1
        if not changed:
            raise ValueError("No populated cells")
        book.save(dest)
    finally:
        book.close()


def write_pdf(dest, value):
    from reportlab.pdfgen.canvas import Canvas
    doc=Canvas(str(dest),pagesize=(612,792),invariant=True)
    position=None
    for line in value.splitlines():
        for part in textwrap.wrap(line,92) or [""]:
            if position is None or position<48:
                if position is not None:
                    doc.showPage()
                doc.setFont("Courier",9)
                position=746
            doc.drawString(45,position,part)
            position-=12
    doc.save()


def write_drawing(dest, template, payload):
    import ezdxf
    if not isinstance(payload,list):
        raise ValueError("Expected a list of drawing primitives")
    doc=ezdxf.readfile(template) if template else ezdxf.new("R2010")
    model=doc.modelspace()
    initial=len(model)
    for item in payload:
        if not isinstance(item,list) or len(item)<4:
            continue
        kind,layer,*args=item
        if not isinstance(layer,str) or not layer or any(c in '<>/\\":;?*|=\r\n' for c in layer):
            continue
        label=args.pop() if kind=="text" else None
        if any(type(x) not in (int,float) or abs(x)>1e10 or not math.isfinite(x) for x in args):
            continue
        if layer not in doc.layers:
            doc.layers.add(layer)
        attrs={"layer":layer}
        if kind=="line" and len(args)==4:
            model.add_line(args[:2],args[2:],dxfattribs=attrs)
        elif kind=="box" and len(args)==4:
            a,b,c,d=args
            model.add_lwpolyline([(a,b),(c,b),(c,d),(a,d)],close=True,dxfattribs=attrs)
        elif kind=="poly" and len(args)>=6 and len(args)%2==0:
            model.add_lwpolyline(list(zip(args[::2],args[1::2])),close=True,dxfattribs=attrs)
        elif kind=="circle" and len(args)==3 and args[2]>0:
            model.add_circle(args[:2],args[2],dxfattribs=attrs)
        elif kind=="text" and len(args)==3 and args[2]>0 and isinstance(label,str) and label.strip():
            model.add_text(label,height=args[2],dxfattribs=attrs).set_placement(args[:2])
    if len(model)==initial:
        raise ValueError("No valid drawing primitives")
    doc.saveas(dest)


def render(stage, samples, data, save):
    written=[]
    rejected={}
    for name,value in data.items():
        path=stage/name
        suffix=path.suffix.lower()
        try:
            if suffix==".xlsx":
                write_book(path,samples[name],value)
            elif suffix==".dxf":
                write_drawing(path,samples.get(name),value)
            elif not isinstance(value,str) or not value.strip():
                raise ValueError("Empty text document")
            elif suffix==".pdf":
                write_pdf(path,value)
            elif suffix in {".md",".txt"}:
                path.write_text(value,encoding="utf-8")
            else:
                raise ValueError("Unexpected output format")
        except ValueError as exc:
            if path.is_file():
                path.unlink()
            rejected[name]=str(exc)[:80]
            continue
        save()
        written.append(name)
    return written,rejected
