"""``/departments``: store navigation."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import get_product_service
from app.api.schemas.product import DepartmentOut
from app.services.product.service import ProductService

router = APIRouter(tags=["Catalog"])


@router.get("/departments", response_model=list[DepartmentOut], summary="Store departments")
def list_departments(
    products: Annotated[ProductService, Depends(get_product_service)],
) -> list[DepartmentOut]:
    """Departments in navigation order; use ``slug`` as the search ``department`` filter."""
    return [DepartmentOut.from_domain(d) for d in products.departments()]
