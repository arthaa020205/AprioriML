from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

from model.apriori_model import run_apriori, get_recommendations

app = FastAPI(
    title="Spotify Apriori Association System",
    description="Sistem analisis asosiasi karakteristik lagu Spotify menggunakan algoritma Apriori"
)

templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"request": request}
    )


@app.post("/process")
def process(
    request: Request,
    missing_method: str = Form("drop"),
    outlier_method: str = Form("keep"),
    min_support: float = Form(0.05),
    min_confidence: float = Form(0.5),
    min_zhang: float = Form(0.0),
    selected_item: str = Form("")
):
    result = run_apriori(
        missing_method=missing_method,
        outlier_method=outlier_method,
        min_support=min_support,
        min_confidence=min_confidence,
        min_zhang=min_zhang
    )

    recommendations = get_recommendations(
        result["rules"],
        selected_item
    )

    chart_rules = result["rules"][:10]

    context = {
        "request": request,
        "summary": result["summary"],
        "rules": result["rules"],
        "chart_rules": chart_rules,
        "recommendation_items": result["recommendation_items"],
        "recommendations": recommendations,
        "missing_method": missing_method,
        "outlier_method": outlier_method,
        "min_support": min_support,
        "min_confidence": min_confidence,
        "min_zhang": min_zhang,
        "selected_item": selected_item
    }

    return templates.TemplateResponse(
        request=request,
        name="result.html",
        context=context
    )