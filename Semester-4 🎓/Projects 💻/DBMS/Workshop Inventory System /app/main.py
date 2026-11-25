from fastapi import FastAPI
from app.api import auth, products, categories, sales, stock
from app.db.session import engine, Base
from app.core.config import settings

# Create tables
Base.metadata.create_all(bind=engine)

app = FastAPI(title=settings.PROJECT_NAME)

# Include Routers
app.include_router(auth.router, prefix="/auth", tags=["Authentication"])
app.include_router(categories.router, prefix="/categories", tags=["Categories"])
app.include_router(products.router, prefix="/products", tags=["Products"])
app.include_router(sales.router, prefix="/sales", tags=["Sales"])
app.include_router(stock.router, prefix="/stock", tags=["Stock Management"])

@app.get("/")
def root():
    return {"message": "Welcome to the Workshop Inventory Management System API"}
