"""Run from project root: python tests/smoke.py healthy.jpg mosaic.jpg other.jpg [baseline.json]"""
import hashlib, io, json, resource, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from werkzeug.exceptions import RequestEntityTooLarge
from streamlit.testing.v1 import AppTest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from streamlit_backend import evaluation,predict,preview,UploadError
photos=[Path(x) for x in sys.argv[1:4]]
assert len(photos)==3

data=evaluation()
assert data["count"]==376
print("Verified evaluation",data["report"]["accuracy"],data["report"]["macro avg"]["f1-score"])

def run_photo(p):
    result=predict(p.name,p.read_bytes())
    images=result.pop("images")
    result["photo"]=p.name
    result["hashes"]={f:hashlib.sha256(images[field]).hexdigest() for field,f in
        {"image_url":"foto.jpg","input_url":"masukan.png","heat_url":"heatmap.png","gradcam_url":"overlay.jpg"}.items()}
    for im in images.values(): Image.open(io.BytesIO(im)).verify()
    assert abs(sum(x["value"] for x in result["probabilities"])-100)<.001
    return result
actual=[run_photo(p) for p in photos]
if len(sys.argv)>4:
    baseline=json.loads(Path(sys.argv[4]).read_text())
    assert actual==baseline, (actual, baseline)
    print("PASS identical original predictions, probabilities and four image SHA-256 for all 3 photos")
print("Predictions:",[(r["prediction"],r["confidence"]) for r in actual])
assert {r["prediction"] for r in actual}=={"Healthy","Mosaic","Leaf Blight"}

def invalid(name,content,exc):
    try: preview(name,content)
    except exc: return
    raise AssertionError("Accepted invalid file: "+name)

def png(size):
    b=io.BytesIO(); Image.new("RGB",size,(20,120,30)).save(b,format="PNG"); return b.getvalue()
invalid("bad.txt",b"x",UploadError)
invalid("corrupt.jpg",b"x",UploadError)
invalid("large.jpg",b"x"*(8*1024*1024+1),RequestEntityTooLarge)
invalid("huge.png",png((6000,4001)),RequestEntityTooLarge)
invalid("tiny.png",png((31,32)),UploadError)
with ThreadPoolExecutor(max_workers=2) as pool:
    results=list(pool.map(run_photo,photos[:2]))
assert results==actual[:2]
print("PASS invalid uploads, concurrent predictions")

# Streamlit testing framework exercises the widgets and script, not browser rendering.
def assert_ok(at): assert not at.exception, [(e.message,) for e in at.exception]
def click(at,label):
    next(b for b in at.button if b.label==label).click().run()
    assert_ok(at)
at=AppTest.from_file(str(ROOT/"streamlit_app.py"),default_timeout=60).run()
assert_ok(at)
click(at,"Klasifikasikan")
assert any("Pilih gambar" in e.value for e in at.error)
for p, reference in zip(photos, actual):
    at.file_uploader[0].upload(p.name,p.read_bytes(),"image/jpeg").run()
    assert_ok(at)
    assert "preview_data" in at.session_state
    click(at,"Klasifikasikan")
    assert at.session_state["result"]["prediction"]==reference["prediction"]
    assert len(at.get("html"))==5, len(at.get("html"))  # preview + four results
    assert len(at.get("progress"))==3
    assert all("data:image/" in item.proto.body for item in at.get("html"))
    at.radio[0].set_value("Evaluasi model").run()
    assert_ok(at)
    assert any(m.label=="Accuracy" and m.value=="90.69%" for m in at.metric)
    assert len(at.dataframe)==2
    assert at.session_state["result"]["prediction"]==reference["prediction"]
    at.radio[0].set_value("Klasifikasi").run()
    assert_ok(at)
    assert at.session_state["result"]["prediction"]==reference["prediction"]
# independent sessions: another AppTest instance cannot see our result.
other=AppTest.from_file(str(ROOT/"streamlit_app.py"),default_timeout=60).run()
assert_ok(other)
assert "result" not in other.session_state
other.file_uploader[0].upload(photos[0].name,photos[0].read_bytes(),"image/jpeg").run()
click(other,"Klasifikasikan")
assert other.session_state["result"]["prediction"]==actual[0]["prediction"]
assert at.session_state["result"]["prediction"]==actual[-1]["prediction"]
click(at,"Hapus foto dan hasil sesi")
assert "result" not in at.session_state
assert "result" in other.session_state
print("PASS Streamlit widgets, missing upload, preview payload, 3 classes, embedded images, evaluation, navigation, isolated sessions, delete")
print("Peak RSS MiB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
