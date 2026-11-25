from sqlalchemy import Column, Integer, String, Float, ForeignKey, DateTime, Enum, text
from sqlalchemy.orm import relationship
from app.db.session import Base
import datetime

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False)
    email = Column(String(100), unique=True, index=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    role = Column(Enum("admin", "salesman"), nullable=False)
    
    sales = relationship("Sale", back_populates="user")

class Category(Base):
    __tablename__ = "categories"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), unique=True, nullable=False)
    
    products = relationship("Product", back_populates="category")

class Product(Base):
    __tablename__ = "products"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False)
    category_id = Column(Integer, ForeignKey("categories.id"))
    price = Column(Float, nullable=False)
    quantity = Column(Integer, default=0)
    discount = Column(Float, default=0.0)
    
    category = relationship("Category", back_populates="products")
    sales = relationship("Sale", back_populates="product")
    stock_logs = relationship("StockLog", back_populates="product")

class Sale(Base):
    __tablename__ = "sales"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    product_id = Column(Integer, ForeignKey("products.id"))
    quantity = Column(Integer, nullable=False)
    original_price = Column(Float, nullable=False)
    discount_applied = Column(Float, default=0.0)
    final_price = Column(Float, nullable=False)
    created_at = Column(DateTime, server_default=text("CURRENT_TIMESTAMP"))
    
    user = relationship("User", back_populates="sales")
    product = relationship("Product", back_populates="sales")

class StockLog(Base):
    __tablename__ = "stock_logs"
    id = Column(Integer, primary_key=True, index=True)
    product_id = Column(Integer, ForeignKey("products.id"))
    change_type = Column(Enum("SALE", "MANUAL_ADJUST"), nullable=False)
    quantity_changed = Column(Integer, nullable=False)
    timestamp = Column(DateTime, server_default=text("CURRENT_TIMESTAMP"))
    
    product = relationship("Product", back_populates="stock_logs")
