from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List
from app.db.session import get_db
from app.core.deps import get_current_admin, get_current_user
from app.models.models import Product, User, StockLog
from app.schemas.schemas import StockUpdate, StockLog as StockLogSchema, Product as ProductSchema

router = APIRouter()

@router.get("/", response_model=List[ProductSchema])
def get_stock_levels(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    return db.query(Product).all()

@router.put("/{id}", response_model=ProductSchema)
def adjust_stock(
    id: int,
    stock_in: StockUpdate,
    db: Session = Depends(get_db),
    admin: User = Depends(get_current_admin)
):
    product = db.query(Product).filter(Product.id == id).first()
    if not product:
        raise HTTPException(status_code=404, detail="Product not found")
    
    product.quantity += stock_in.quantity_changed
    
    if product.quantity < 0:
        raise HTTPException(status_code=400, detail="Stock cannot be negative")
    
    # Create Stock Log
    db_log = StockLog(
        product_id=product.id,
        change_type="MANUAL_ADJUST",
        quantity_changed=stock_in.quantity_changed
    )
    
    db.add(db_log)
    db.commit()
    db.refresh(product)
    return product

@router.get("/logs", response_model=List[StockLogSchema])
def get_stock_logs(
    db: Session = Depends(get_db),
    admin: User = Depends(get_current_admin)
):
    return db.query(StockLog).all()
