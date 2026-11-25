from pydantic import BaseModel, EmailStr
from typing import Optional, List
from datetime import datetime

# Token Schemas
class Token(BaseModel):
    access_token: str
    token_type: str

class TokenPayload(BaseModel):
    sub: Optional[int] = None

# User Schemas
class UserBase(BaseModel):
    name: str
    email: EmailStr
    role: str

class UserCreate(UserBase):
    password: str

class User(UserBase):
    id: int
    class Config:
        from_attributes = True

# Category Schemas
class CategoryBase(BaseModel):
    name: str

class CategoryCreate(CategoryBase):
    pass

class Category(CategoryBase):
    id: int
    class Config:
        from_attributes = True

# Product Schemas
class ProductBase(BaseModel):
    name: str
    category_id: int
    price: float
    quantity: int = 0
    discount: float = 0.0

class ProductCreate(ProductBase):
    pass

class ProductUpdate(BaseModel):
    name: Optional[str] = None
    category_id: Optional[int] = None
    price: Optional[float] = None
    quantity: Optional[int] = None
    discount: Optional[float] = None

class Product(ProductBase):
    id: int
    class Config:
        from_attributes = True

# Sale Schemas
class SaleCreate(BaseModel):
    product_id: int
    quantity: int

class Sale(BaseModel):
    id: int
    user_id: int
    product_id: int
    quantity: int
    original_price: float
    discount_applied: float
    final_price: float
    created_at: datetime
    class Config:
        from_attributes = True

# Stock Schemas
class StockUpdate(BaseModel):
    quantity_changed: int

class StockLog(BaseModel):
    id: int
    product_id: int
    change_type: str
    quantity_changed: int
    timestamp: datetime
    class Config:
        from_attributes = True
