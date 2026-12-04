"""Product, department and recommendation responses."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.services.product.catalog import Department
from app.services.product.model import Product, ProductSummary


def image_url(api_prefix: str, product_id: str) -> str:
    """URL of a product photo on this API."""
    return f"{api_prefix}/images/{product_id}"


class ProductCard(BaseModel):
    """What a product card shows."""

    product_id: str = Field(examples=["0111586001"], description="10-digit article ID.")
    product_code: str = Field(examples=["0111586"], description="Design shared by its colourways.")
    name: str = Field(examples=["W Tights"])
    category: str = Field(examples=["Leggings/Tights"])
    colour: str = Field(examples=["Black"])
    department: str = Field(examples=["Ladieswear"], description="H&M index group.")
    image_url: str = Field(examples=["/api/v1/images/0111586001"])

    @classmethod
    def from_domain(cls, summary: ProductSummary, api_prefix: str) -> ProductCard:
        """Build from a ``ProductSummary``."""
        return cls(
            product_id=summary.product_id,
            product_code=summary.product_code,
            name=summary.name,
            category=summary.category,
            colour=summary.colour,
            department=summary.department,
            image_url=image_url(api_prefix, summary.product_id),
        )


class ProductDetail(ProductCard):
    """The product page."""

    product_group: str = Field(examples=["Garment Lower body"])
    description: str
    has_image: bool

    @classmethod
    def from_product(cls, product: Product, api_prefix: str) -> ProductDetail:
        """Build from a ``Product``."""
        card = ProductCard.from_domain(product.summary, api_prefix)
        return cls(
            **card.model_dump(),
            product_group=product.product_group,
            description=product.description,
            has_image=product.has_image,
        )


class ProductListResponse(BaseModel):
    """``GET /products``: the "New in" grid."""

    count: int
    results: list[ProductCard]


class DepartmentOut(BaseModel):
    """One store department."""

    slug: str = Field(examples=["women"], description="Value for the `department` filter.")
    label: str = Field(examples=["Women"])
    index_group: str = Field(examples=["Ladieswear"])

    @classmethod
    def from_domain(cls, department: Department) -> DepartmentOut:
        """Build from a ``Department``."""
        return cls(slug=department.slug, label=department.label, index_group=department.index_group)
