from .admin_routes import admin_bp
from .annotation_routes import annotation_bp
from .auth_routes import auth_bp
from .prediction_routes import prediction_bp
from .report_routes import report_bp


ALL_BLUEPRINTS = [auth_bp, admin_bp, prediction_bp, annotation_bp, report_bp]

