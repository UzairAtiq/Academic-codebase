from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List
from app.db.session import get_db
from app.core.deps import get_current_user
from app.models.models import Sale, Product, User, StockLog
from app.schemas.schemas import SaleCreate, Sale as SaleSchema

router = APIRouter()

@router.post("/", response_model=SaleSchema)
def create_sale(
    sale_in: SaleCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    product = db.query(Product).filter(Product.id == sale_in.product_id).first()
    if not product:
        raise HTTPException(status_code=404, detail="Product not found")
    
    if product.quantity < sale_in.quantity:
        raise HTTPException(status_code=400, detail="Insufficient stock")
    
    original_price = product.price
    discount_applied = product.discount * sale_in.quantity
    final_price = (original_price * sale_in.quantity) - discount_applied
    
    # Create Sale
    db_sale = Sale(
        user_id=current_user.id,
        product_id=product.id,
        quantity=sale_in.quantity,
        original_price=original_price,
        discount_applied=discount_applied,
        final_price=final_price
    )
    
    # Update Product Stock
    product.quantity -= sale_in.quantity
    
    # Create Stock Log
    db_log = StockLog(
        product_id=product.id,
        change_type="SALE",
        quantity_changed=-sale_in.quantity
    )
    
    db.add(db_sale)
    db.add(db_log)
    db.commit()
    db.refresh(db_sale)
    return db_sale

@router.get("/", response_model=List[SaleSchema])
def get_sales(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    if current_user.role == "admin":
        return db.query(Sale).all()
    return db.query(Sale).filter(Sale.user_id == current_user.id).all()
