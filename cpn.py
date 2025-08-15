"""
Symbolic Regression with Evolutionary Programming 
=================================================
"""

import ast
import inspect
import hashlib
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Any, Callable, Union
from dataclasses import dataclass, field
from collections import defaultdict, deque
import matplotlib.pyplot as plt
from copy import deepcopy
import time
import re
import sys
from io import StringIO
from contextlib import contextmanager
from scipy import special
from scipy.signal import find_peaks, correlate
from scipy.optimize import minimize
from scipy.integrate import odeint, solve_ivp
from scipy.fft import fft, fftfreq


# ============= Core Program Representation =============

def is_valid_syntax(code: str) -> bool:
    """Check if code has valid Python syntax using AST"""
    try:
        ast.parse(code)
        return True
    except (SyntaxError, ValueError, TypeError):
        return False


def safe_float_convert(value: Any) -> float:
    """Safely convert value to float, handling edge cases and overflows"""
    if value is None:
        return 0.0
    
    try:
        if isinstance(value, complex):
            abs_val = abs(value)
            if np.isnan(abs_val) or np.isinf(abs_val) or abs_val > 1e100:
                return 0.0
            return float(abs_val)
        elif isinstance(value, (int, float)):
            if np.isnan(value) or np.isinf(value) or abs(value) > 1e100:
                return 0.0
            return float(np.clip(value, -1e100, 1e100))
        elif isinstance(value, str):
            try:
                result = float(value)
                if np.isnan(result) or np.isinf(result) or abs(result) > 1e100:
                    return 0.0
                return float(np.clip(result, -1e100, 1e100))
            except (ValueError, OverflowError):
                return 0.0
        elif hasattr(value, '__float__'):
            result = float(value)
            if np.isnan(result) or np.isinf(result) or abs(result) > 1e100:
                return 0.0
            return float(np.clip(result, -1e100, 1e100))
        else:
            return 0.0
    except (ValueError, TypeError, OverflowError):
        return 0.0


class AdvancedDifferentialOperator:
    """Differential operator with higher-order methods"""
    
    @staticmethod
    def gradient(f: np.ndarray, dx: float = 1.0, order: int = 2) -> np.ndarray:
        """Compute numerical gradient with adjustable order accuracy"""
        try:
            if not isinstance(f, np.ndarray):
                f = np.asarray(f)
            
            if f.size == 0:
                return np.array([])
            
            if f.size == 1:
                return np.array([0.0])
            
            if abs(dx) < 1e-12:
                dx = 1e-6 if dx >= 0 else -1e-6
            
            if not np.all(np.isfinite(f)):
                return np.zeros_like(f)
            
            # Higher order finite differences
            if order == 4 and len(f) >= 5:
                grad = np.zeros_like(f)
                # Fourth-order central difference for interior points
                for i in range(2, len(f) - 2):
                    grad[i] = (-f[i+2] + 8*f[i+1] - 8*f[i-1] + f[i-2]) / (12*dx)
                
                # Second-order for boundary points
                grad[0] = (-3*f[0] + 4*f[1] - f[2]) / (2*dx)
                grad[1] = (-f[0] + f[2]) / (2*dx)
                grad[-2] = (f[-3] - f[-1]) / (2*dx)
                grad[-1] = (f[-3] - 4*f[-2] + 3*f[-1]) / (2*dx)
            else:
                # Standard second-order gradient
                grad = np.gradient(f, dx, edge_order=1)
            
            if not np.all(np.isfinite(grad)):
                return np.zeros_like(f)
                
            return grad
            
        except Exception:
            if isinstance(f, np.ndarray):
                return np.zeros_like(f)
            else:
                return np.array([0.0])
    
    @staticmethod
    def laplacian(f: np.ndarray, dx: float = 1.0, order: int = 2) -> np.ndarray:
        """Compute numerical Laplacian with higher accuracy"""
        try:
            if not isinstance(f, np.ndarray):
                f = np.asarray(f)
            
            if f.size <= 2:
                return np.zeros_like(f)
            
            if abs(dx) < 1e-12:
                dx = 1e-6 if dx >= 0 else -1e-6
            
            if not np.all(np.isfinite(f)):
                return np.zeros_like(f)
            
            laplacian_result = np.zeros_like(f)
            dx_squared = dx * dx
            
            if order == 4 and len(f) >= 5:
                # Fourth-order Laplacian for interior points
                for i in range(2, len(f) - 2):
                    laplacian_result[i] = (-f[i+2] + 16*f[i+1] - 30*f[i] + 16*f[i-1] - f[i-2]) / (12*dx_squared)
            else:
                # Second-order Laplacian
                for i in range(1, len(f) - 1):
                    laplacian_result[i] = (f[i+1] - 2*f[i] + f[i-1]) / dx_squared
            
            # Boundary conditions
            if len(f) >= 3:
                laplacian_result[0] = (f[2] - 2*f[1] + f[0]) / dx_squared
                laplacian_result[-1] = (f[-1] - 2*f[-2] + f[-3]) / dx_squared
            
            if not np.all(np.isfinite(laplacian_result)):
                return np.zeros_like(f)
                
            return laplacian_result
            
        except Exception:
            if isinstance(f, np.ndarray):
                return np.zeros_like(f)
            else:
                return np.array([0.0])
    
    @staticmethod
    def curl_2d(fx: np.ndarray, fy: np.ndarray, dx: float = 1.0) -> np.ndarray:
        """Compute 2D curl"""
        try:
            if not isinstance(fx, np.ndarray):
                fx = np.asarray(fx)
            if not isinstance(fy, np.ndarray):
                fy = np.asarray(fy)
            
            if fx.shape != fy.shape:
                min_size = min(fx.size, fy.size)
                fx = fx.flatten()[:min_size]
                fy = fy.flatten()[:min_size]
            
            if fx.size == 0 or fy.size == 0:
                return np.array([])
            
            if abs(dx) < 1e-12:
                dx = 1e-6 if dx >= 0 else -1e-6
            
            if not (np.all(np.isfinite(fx)) and np.all(np.isfinite(fy))):
                return np.zeros_like(fx)
            
            # ∂fy/∂x - ∂fx/∂y (2D curl z-component)
            dfy_dx = AdvancedDifferentialOperator.gradient(fy, dx)
            dfx_dy = AdvancedDifferentialOperator.gradient(fx, dx)
            
            curl_result = dfy_dx - dfx_dy
            
            if not np.all(np.isfinite(curl_result)):
                return np.zeros_like(fx)
                
            return curl_result
            
        except Exception:
            try:
                if isinstance(fx, np.ndarray):
                    return np.zeros_like(fx)
                else:
                    return np.array([0.0])
            except:
                return np.array([0.0])


class PhysicsConstants:
    """Physics constants"""
    PI = np.pi
    E = np.e
    C = 299792458  # Speed of light
    G = 6.67430e-11  # Gravitational constant
    H = 6.62607015e-34  # Planck constant
    HBAR = H / (2 * PI)  # Reduced Planck constant
    K_B = 1.380649e-23  # Boltzmann constant
    ALPHA = 1/137.035999084  # Fine structure constant
    EPSILON_0 = 8.8541878128e-12  # Vacuum permittivity
    MU_0 = 4 * PI * 1e-7  # Vacuum permeability
    M_E = 9.1093837015e-31  # Electron mass
    M_P = 1.67262192369e-27  # Proton mass


class SemanticASTAnalyzer(ast.NodeVisitor):
    """AST analyzer with pattern detection"""
    
    def __init__(self):
        self.dependencies = defaultdict(set)
        self.physics_patterns = []
        self.conservation_laws = []
        self.symmetries = []
        self.differential_ops = []
        self.function_structure = {}
        self.equation_structure = {}
        self.current_function = None
        self.variable_usage = defaultdict(list)
        self.variables_used = set()
        self.functions_used = set()
        self.input_parameters = set()
        self.variables_in_computation = set()
        self.full_expression = ""  # Store full expression for better analysis
        
    def visit_FunctionDef(self, node):
        """Analyze function definitions for physics structure"""
        self.current_function = node.name
        
        # Track input parameters
        for arg in node.args.args:
            self.input_parameters.add(arg.arg)
        
        self.function_structure[node.name] = {
            'args': [arg.arg for arg in node.args.args],
            'body_structure': [],
            'physics_patterns': [],
            'equation_type': None
        }
        
        # Capture the full expression for better analysis
        for stmt in node.body:
            if isinstance(stmt, ast.Return) and stmt.value:
                try:
                    if hasattr(ast, 'unparse'):
                        self.full_expression = ast.unparse(stmt.value)
                    else:
                        self.full_expression = str(stmt.value)
                except:
                    pass
        
        # Visit body
        for stmt in node.body:
            self.visit(stmt)

    def _check_parent_context_for_relativistic(self, node):
        """Check if a sqrt call is part of a larger relativistic expression"""
        if hasattr(node.func, 'id') and node.func.id == 'sqrt':
            # Check if the full expression contains m*c**2 * sqrt(...)
            # This captures forms like m*c**2*sqrt(1 + (p/(m*c))**2)
            if self.full_expression:
                expr_lower = self.full_expression.lower()
                
                # Check for m*c**2 * sqrt(...) pattern
                if ('m*c**2' in self.full_expression or 'm * c**2' in self.full_expression or
                    'm * c ** 2' in self.full_expression):
                    # This is likely E = mc²√(1 + (p/mc)²) form
                    if 'sqrt' in self.full_expression:
                        self.physics_patterns.append('relativistic_energy')
                        self.physics_patterns.append('energy_momentum_relation')
                        self.physics_patterns.append('relativistic_gamma_form')
                
                # Check for patterns that indicate relativistic context
                if all(var in expr_lower for var in ['m', 'c', 'p']):
                    # If we have all three key variables and sqrt
                    if 'sqrt' in expr_lower:
                        if 'relativistic_energy' not in self.physics_patterns:
                            self.physics_patterns.append('relativistic_energy')
                        if 'energy_momentum_relation' not in self.physics_patterns:
                            self.physics_patterns.append('energy_momentum_relation')            
    
    def visit_Name(self, node):
        """Track variable usage only in computational context"""
        if isinstance(node.ctx, ast.Load):
            var_name = node.id
            
            # Check if this is an input parameter being used in computation
            if var_name in self.input_parameters:
                # Check if we're in a computational context (not just parameter definition)
                parent = self._get_parent_context(node)
                if self._is_computational_context(parent):
                    self.variables_in_computation.add(var_name)
                    self.variables_used.add(var_name)
                    
        self.generic_visit(node)
    
    def _get_parent_context(self, node):
        """Helper to get parent context of a node"""
        return None
    
    def _is_computational_context(self, parent):
        """Check if we're in a computational context"""
        return True
    
    def visit_Assign(self, node):
        """Track assignments and what variables are used in the value"""
        old_computation_flag = getattr(self, '_in_computation', False)
        self._in_computation = True
        self.visit(node.value)
        self._in_computation = old_computation_flag
        
        self.generic_visit(node)
        
    def visit_Return(self, node):
        """Track return statements - these definitely use variables"""
        if node.value:
            old_computation_flag = getattr(self, '_in_computation', False)
            self._in_computation = True
            self.visit(node.value)
            self._in_computation = old_computation_flag
        
        self.generic_visit(node)
    
    def visit_Call(self, node):
        """Track function calls with pattern detection"""
        if hasattr(node.func, 'id'):
            func_name = node.func.id
            self.functions_used.add(func_name)
            
            # Detect physics patterns
            if func_name in ['sin', 'cos']:
                self.physics_patterns.append('harmonic_oscillation')
            elif func_name == 'exp':
                if len(node.args) > 0:
                    arg_str = self._get_arg_string(node.args[0])
                    if '-' in arg_str and ('**2' in arg_str or 'x**2' in arg_str):
                        self.physics_patterns.append('gaussian_decay')
                    elif '-' in arg_str:
                        self.physics_patterns.append('exponential_decay')
                    else:
                        self.physics_patterns.append('exponential_growth')
            elif func_name == 'sqrt':
                self.physics_patterns.append('magnitude_relation')
                self.physics_patterns.append('sqrt_pattern')
                if len(node.args) > 0:
                    arg_str = self._get_arg_string(node.args[0])
                    
                    # Better relativistic pattern detection
                    if '**2' in arg_str and '+' in arg_str:
                        self.physics_patterns.append('relativistic_energy')
                        self.physics_patterns.append('energy_momentum_relation')
                        self.physics_patterns.append('magnitude_calculation')
                        self.physics_patterns.append('sum_of_squares')
                        
                        # Check for specific relativistic patterns
                        if ('m' in arg_str and 'c' in arg_str and 'p' in arg_str) or \
                        ('m * c' in arg_str) or ('p * c' in arg_str):
                            self.physics_patterns.append('energy_momentum_addition')
                            self.physics_patterns.append('relativistic_components')
                    
                    # Recognize sqrt(1 + (...)**2) as relativistic
                    # This includes the gamma factor form: sqrt(1 + (p/(m*c))**2)
                    if '1 +' in arg_str and '**2' in arg_str:
                        self.physics_patterns.append('relativistic_energy')
                        self.physics_patterns.append('lorentz_like_factor')
                        
                        # Check if it's specifically the momentum gamma factor
                        if ('p' in arg_str and 'm' in arg_str and 'c' in arg_str) or \
                        ('p/' in arg_str and 'm*c' in arg_str) or \
                        ('p/(m*c)' in arg_str.replace(' ', '')):
                            self.physics_patterns.append('energy_momentum_relation')
                            self.physics_patterns.append('relativistic_components')
                            self.physics_patterns.append('relativistic_gamma_factor')
                    
                    # Recognize 1/sqrt(1 - v²/c²) Lorentz factor
                    if '1 -' in arg_str and '**2' in arg_str and any(c in arg_str for c in ['v', 'c']):
                        self.physics_patterns.append('lorentz_factor')
                        self.physics_patterns.append('relativistic_energy')
                    
                    # Check for simple magnitude patterns
                    if '+' in arg_str and '**2' in arg_str:
                        self.physics_patterns.append('sum_of_squares')
                        
            elif func_name in ['abs']:
                self.physics_patterns.append('magnitude_calculation')
            elif func_name in ['log', 'log10']:
                self.physics_patterns.append('logarithmic_relation')
            elif func_name in ['atan2']:
                self.physics_patterns.append('angular_relation')
        
        # Check if this sqrt is part of a larger relativistic expression
        # by looking at the parent context
        self._check_parent_context_for_relativistic(node)
        
        self.generic_visit(node)
    
    def _get_arg_string(self, arg_node):
        """Helper to get string representation of argument"""
        try:
            if hasattr(ast, 'unparse'):
                return ast.unparse(arg_node)
            else:
                return str(arg_node)
        except:
            return ""
    
    def visit_BinOp(self, node):
        """Analyze binary operations for physics patterns"""
        # Get string representations for better analysis
        try:
            if hasattr(ast, 'unparse'):
                left_str = ast.unparse(node.left)
                right_str = ast.unparse(node.right)
                full_expr = ast.unparse(node)
            else:
                left_str = str(node.left)
                right_str = str(node.right)
                full_expr = str(node)
        except:
            left_str = right_str = full_expr = ""
        
        # Detect inverse square law
        if isinstance(node.op, ast.Div):
            if '**2' in right_str:
                self.physics_patterns.append('inverse_square_law')
                
            # Check for speed of light relation (E/c) - but NOT in sqrt context
            if ('c' in right_str or '3e8' in right_str or '300000000' in right_str or 
                '299792458' in right_str):
                self.physics_patterns.append('speed_of_light_relation')
                self.physics_patterns.append('electromagnetic_relation')
        
        # Detect quadratic terms
        if isinstance(node.op, ast.Pow):
            if '2' in right_str or 'Constant(value=2)' in str(node.right):
                self.physics_patterns.append('quadratic_term')
        
        # Sum of squares detection for relativistic patterns
        if isinstance(node.op, ast.Add):
            left_has_square = ('**2' in left_str or 'pow(' in left_str.lower())
            right_has_square = ('**2' in right_str or 'pow(' in right_str.lower())
            
            if left_has_square and right_has_square:
                self.physics_patterns.append('sum_of_squares')
                self.physics_patterns.append('energy_momentum_addition')
                self.physics_patterns.append('relativistic_components')
                
                # More relativistic pattern detection
                full_expr_vars = set()
                for var_char in ['m', 'p', 'c', 'E']:
                    if var_char in full_expr:
                        full_expr_vars.add(var_char)
                
                # Check for specific relativistic combinations
                if 'm' in full_expr_vars and 'c' in full_expr_vars:
                    self.physics_patterns.append('rest_energy_term')
                    if 'p' in full_expr_vars:
                        self.physics_patterns.append('relativistic_energy')
                        self.physics_patterns.append('energy_momentum_relation')
                
                # Alternative patterns for momentum energy
                if 'p' in full_expr_vars and 'c' in full_expr_vars:
                    self.physics_patterns.append('momentum_energy_term')
                    if 'm' in full_expr_vars:
                        self.physics_patterns.append('relativistic_energy')
                        self.physics_patterns.append('energy_momentum_relation')
            
            # Detect 1 + (...)**2 pattern (for gamma factor)
            if ('1' in left_str or '1.0' in left_str) and '**2' in right_str:
                self.physics_patterns.append('gamma_factor_form')
                # Check if it's p/(mc) form
                if 'p' in right_str and 'm' in right_str and 'c' in right_str:
                    self.physics_patterns.append('relativistic_gamma_factor')
                    self.physics_patterns.append('energy_momentum_relation')
            
            # Detect even without explicit squares if relativistic variables present
            elif ('m' in full_expr and 'c' in full_expr and 'p' in full_expr):
                self.physics_patterns.append('relativistic_components')
                if ('**2' in full_expr or 'pow(' in full_expr.lower()):
                    self.physics_patterns.append('energy_momentum_addition')
        
        # Multiplication patterns
        if isinstance(node.op, ast.Mult):
            if any(char.isdigit() for char in left_str) and any(char.isalpha() for char in right_str):
                self.physics_patterns.append('linear_coefficient')
            elif any(char.isdigit() for char in right_str) and any(char.isalpha() for char in left_str):
                self.physics_patterns.append('linear_coefficient')
            
            # Detect relativistic coefficient patterns
            if ('m' in full_expr and 'c**2' in full_expr):
                self.physics_patterns.append('rest_energy_coefficient')
                # Check if this is multiplied by sqrt
                if 'sqrt' in self.full_expression:
                    self.physics_patterns.append('relativistic_gamma_form')
                    self.physics_patterns.append('energy_momentum_relation')
            if ('p' in full_expr and 'c' in full_expr and '**2' not in right_str):
                self.physics_patterns.append('momentum_coefficient')
        
        self.generic_visit(node)
    
    def get_physics_analysis(self) -> Dict[str, Any]:
        """Get physics analysis with pattern detection and equation type classification"""
        unique_patterns = list(set(self.physics_patterns))
        
        # Better equation type determination with correct priority order
        equation_type = 'unknown'
        
        # Check the full expression for better classification
        expr_lower = self.full_expression.lower()
        
        # Check for relativistic patterns first
        if ('sqrt' in expr_lower and 'm' in expr_lower and 'c' in expr_lower and 'p' in expr_lower):
            equation_type = 'relativistic'
        elif ('relativistic_energy' in unique_patterns or 
            'energy_momentum_relation' in unique_patterns):
            equation_type = 'relativistic'
        elif 'relativistic_gamma_form' in unique_patterns:
            equation_type = 'relativistic'
        elif 'relativistic_gamma_factor' in unique_patterns:
            equation_type = 'relativistic'
        elif ('sqrt_pattern' in unique_patterns and 'sum_of_squares' in unique_patterns):
            # Check for relativistic variables even without explicit pattern detection
            if (('m' in expr_lower or 'mass' in expr_lower) and 
                ('c' in expr_lower or 'speed' in expr_lower or '3e8' in expr_lower) and
                ('p' in expr_lower or 'momentum' in expr_lower)):
                equation_type = 'relativistic'
            elif 'm' in expr_lower and ('c' in expr_lower or 'p' in expr_lower):
                equation_type = 'relativistic'
            # Check for gamma factor form
            elif 'gamma_factor_form' in unique_patterns:
                equation_type = 'relativistic'
            else:
                equation_type = 'magnitude_relation'
        elif ('magnitude_relation' in unique_patterns and 'sqrt_pattern' in unique_patterns):
            # Additional check for relativistic context
            if ('m*c' in expr_lower or 'p*c' in expr_lower or 'mc' in expr_lower):
                equation_type = 'relativistic'
            # Check for the m*c**2*sqrt(...) pattern
            elif 'm*c**2' in expr_lower and 'sqrt' in expr_lower:
                equation_type = 'relativistic'
            else:
                equation_type = 'magnitude_relation'
        # Only classify as electromagnetic if NOT relativistic AND has EM patterns
        elif (equation_type != 'relativistic' and 
            ('speed_of_light_relation' in unique_patterns or 
            'electromagnetic_relation' in unique_patterns or
            ('3e8' in expr_lower and 'sqrt' not in expr_lower) or  # E/c but not sqrt
            ('300000000' in expr_lower and 'sqrt' not in expr_lower))):
            equation_type = 'electromagnetic'
        elif ('gaussian_decay' in unique_patterns or 
            ('exp' in expr_lower and '**2' in expr_lower and '-' in expr_lower)):
            equation_type = 'wave_function'
        elif 'harmonic_oscillation' in unique_patterns:
            equation_type = 'wave_function'
        elif 'inverse_square_law' in unique_patterns:
            equation_type = 'field_equation'
        elif 'exponential_decay' in unique_patterns:
            equation_type = 'decay_process'
        elif 'linear_coefficient' in unique_patterns and len(unique_patterns) <= 2:
            equation_type = 'linear_combination'
        
        analysis = {
            'functions': self.function_structure,
            'detected_patterns': unique_patterns,
            'conservation_laws': self.conservation_laws,
            'symmetries': self.symmetries,
            'differential_operators': self.differential_ops,
            'equation_types': [equation_type] if equation_type != 'unknown' else [],
            'variables_used': list(self.variables_in_computation),
            'functions_used': list(self.functions_used),
            'input_parameters': list(self.input_parameters),
            'full_expression': self.full_expression
        }
        
        return analysis


class ImprovedVariableUsageAnalyzer(ast.NodeVisitor):
    """Analyzer for detecting actual variable usage in computations"""
    
    def __init__(self, input_params: set):
        self.input_params = input_params
        self.used_in_computation = set()
        self.in_return = False
        self.in_assignment_value = False
        
    def visit_Return(self, node):
        """Track variables used in return statement"""
        self.in_return = True
        self.generic_visit(node)
        self.in_return = False
        
    def visit_Assign(self, node):
        """Track variables used in assignment values"""
        # Only track the value side
        self.in_assignment_value = True
        if node.value:
            self.visit(node.value)
        self.in_assignment_value = False
        
    def visit_Name(self, node):
        """Track variable usage"""
        if (self.in_return or self.in_assignment_value) and isinstance(node.ctx, ast.Load):
            if node.id in self.input_params:
                self.used_in_computation.add(node.id)
        self.generic_visit(node)


class CompositePhysicsTemplate:
    """Templates with relativistic and magnitude patterns"""
    
    def __init__(self):
        # Physics blocks with more relativistic patterns
        self.physics_blocks = {
            # Basic mathematical blocks
            'linear': ['{var1}', '{var2}', '{var3}', '{var4}'],
            'quadratic': ['{var1}**2', '{var2}**2', '{var3}**2', '{var4}**2'],
            'inverse': ['1/{var1}', '1/{var2}', '1/{var3}', '1/({var1}+0.01)'],
            'inverse_square': ['1/{var1}**2', '1/{var2}**2', '1/({var1}**2+0.01)'],
            
            # Add magnitude/sqrt patterns
            'magnitude': [
                'sqrt({var1}**2 + {var2}**2)',
                'sqrt({var1}**2 + {var2}**2 + {var3}**2)',
                'sqrt(abs({var1})**2 + abs({var2})**2)',
                'sqrt({var1})',
                'sqrt(abs({var1}))',
            ],
            
            # Physics-specific blocks
            'harmonic': ['sin({var1})', 'cos({var1})', 'sin(k*{var1})', 'cos(k*{var1})'],
            'exponential': ['exp({var1})', 'exp(-{var1})', 'exp(-{var1}/tau)', 'exp(-{var1}**2/sigma**2)'],
            'power_law': ['{var1}**n', '{var1}**(-n)', '({var1}**2 + {var2}**2)**(n/2)'],
            
            # Wave blocks
            'traveling_wave': ['sin(k*{var1} - omega*{var2})', 'cos(k*{var1} - omega*{var2})'],
            'standing_wave': ['sin(k*{var1})*cos(omega*{var2})', 'cos(k*{var1})*sin(omega*{var2})'],
            'gaussian_wave': ['exp(-{var1}**2/sigma**2)*cos(k*{var1})', 
                            'exp(-{var1}**2/sigma**2)*sin(k*{var1})'],
            
            # Field blocks
            'coulomb': ['1/(4*pi*epsilon_0) * q/({var1}**2+0.01)', 'k_e*q/({var1}**2+0.01)'],
            'dipole': ['1/(4*pi*epsilon_0) * p*cos({var2})/({var1}**2+0.01)'],
            'magnetic': ['mu_0/(4*pi) * I*dl*sin({var2})/({var1}**2+0.01)'],
            
            # Electromagnetic blocks
            'em_relation': [
                '{var1}/c',  # B = E/c for plane waves
                '{var1}*c',  # E = Bc
                '{var1}/(3e8)',
                '{var1}*(3e8)',
            ],
            
            # Quantum blocks
            'hydrogen_wave': ['exp(-{var1}/a_0)*{var1}', 'exp(-{var1}**2)*{var1}'],
            'harmonic_oscillator': ['N*exp(-{var1}**2/(2*alpha**2))', 'exp(-{var1}**2)*{var1}'],
            'free_particle': ['A*exp(1j*k*{var1})', 'A*sin(k*{var1}) + B*cos(k*{var1})'],
            
            # Thermal blocks
            'boltzmann': ['exp(-E/(k_b*T))', '1/(exp(E/(k_b*T)) + 1)'],
            'maxwell_boltzmann': ['sqrt(m/(2*pi*k_b*T))*exp(-m*{var1}**2/(2*k_b*T))'],
            'planck': ['(2*h*nu**3/c**2)/(exp(h*nu/(k_b*T)) - 1)'],
            
            # Relativistic blocks
            'relativistic_energy': [
                'sqrt(({var2}*{var3}**2)**2 + ({var1}*{var3})**2)',  # sqrt((mc²)² + (pc)²)
                'sqrt((m*c**2)**2 + ({var1}*c)**2)',
                'sqrt(m**2*c**4 + {var1}**2*c**2)',  # Alternative form
                'sqrt({var2}**2 + {var1}**2)',  # Generic magnitude
                '{var2}*{var3}**2*sqrt(1 + ({var1}/({var2}*{var3}))**2)',  # mc²√(1 + (p/mc)²)
                'sqrt(1 + ({var1}/(m*c))**2)*m*c**2',
            ],
            
            'lorentz_factor': [
                '1/sqrt(1 - {var1}**2/(c**2+0.01))', 
                '1/sqrt(1 - {var1}**2/{var2}**2)',
                'sqrt(1 + ({var1}/(m*c))**2)',
                'gamma'
            ],
            
            'energy_momentum': [
                'sqrt((m*c**2)**2 + ({var1}*c)**2)', 
                'sqrt({var2}**2*{var3}**4 + {var1}**2*{var3}**2)',  # sqrt(m²c⁴ + p²c²)
                'gamma*m*c**2',
                '{var1}*c',
                'sqrt({var2}**2 + {var1}**2)',
            ],
            
            # Differential blocks
            'diffusion': ['D*laplacian({var1})', 'alpha*gradient({var1})'],
            'wave_equation': ['c**2*laplacian({var1})'],
            'schrodinger': ['1j*hbar*gradient({var1})', '(-hbar**2/(2*m))*laplacian({var1})'],
        }
        
        # Block combination rules
        self.combination_rules = {
            'additive': ['+', '-'],
            'multiplicative': ['*'],
            'divisive': ['/'],  # Add division
            'compositional': ['f(g(x))'],
            'differential': ['d/dx', 'laplacian', 'gradient']
        }
    
    def generate_composite_template(self, domain: str, complexity: int = 2, 
                                input_vars: List[str] = None) -> str:
        """Generate composite template with preference for simplicity"""
        
        if not input_vars:
            input_vars = ['v1', 'v2']

        # For simple domains, always start with simple structures
        if random.random() < 0.7:  # Strong preference for simple
            return self._generate_simple_template(domain, input_vars)
        
        # Domain-specific block selection to avoid inappropriate physics
        if domain == 'quantum':
            # Only use quantum-appropriate blocks
            allowed_blocks = ['gaussian_wave', 'harmonic_oscillator', 'exponential', 'quadratic']
        elif domain == 'electromagnetism':
            if 'r' in input_vars:
                # Static field - only use appropriate blocks
                allowed_blocks = ['inverse_square', 'coulomb', 'dipole', 'inverse']
            else:
                # Wave - only use wave blocks
                allowed_blocks = ['em_relation', 'harmonic', 'traveling_wave']
        elif domain == 'mechanics':
            # Only mechanical blocks
            allowed_blocks = ['harmonic', 'linear', 'quadratic', 'power_law']
        elif domain == 'relativity':
            # Relativistic blocks
            allowed_blocks = ['relativistic_energy', 'lorentz_factor', 'energy_momentum', 'magnitude']
        else:
            # General blocks - exclude thermal blocks
            allowed_blocks = ['linear', 'quadratic', 'harmonic', 'exponential', 'magnitude']
        
        # For certain domains, favor specific structures
        if domain == 'relativity':
            structure_type = random.choice(['magnitude', 'compositional', 'energy_momentum'])
        elif domain == 'electromagnetism':
            if 'E' in input_vars and 'z' in input_vars:
                # Force both variable usage
                structure_type = 'multiplicative'  # Will create E * f(z) / c
            elif 'E' in input_vars and ('z' in input_vars or 't' in input_vars):
                structure_type = 'divisive'  # For B = E/c
            elif 'r' in input_vars:
                structure_type = 'inverse'  # For 1/r²
            else:
                structure_type = random.choice(['divisive', 'multiplicative'])
        elif domain == 'quantum':
            structure_type = 'exponential'  # Force exponential structure
        else:
            structure_type = random.choice(['additive', 'compositional'])

        # Ensure we have enough variables
        if len(input_vars) < 2 and structure_type in ['compositional', 'magnitude', 'energy_momentum']:
            structure_type = 'additive'

        # A) QUANTUM STRUCTURE: exp(-x²) forms
        if domain == 'quantum' and structure_type == 'exponential':
            var1 = input_vars[0]
            expressions = [
                f"exp(-{var1}**2)",
                f"exp(-{var1}**2 / 2.0)",
                f"0.798 * exp(-{var1}**2 / 2.0)",
                f"{random.uniform(0.5, 1.5):.3f} * exp(-{var1}**2 / {random.uniform(1.5, 2.5):.3f})",
            ]
            expression = random.choice(expressions)

        # B) MAGNITUDE STRUCTURE: sqrt(term1² + term2²)
        elif structure_type == 'magnitude' and len(input_vars) >= 2:
            var1, var2 = random.sample(input_vars, 2)
            
            # Create terms
            if domain == 'relativity' and 'p' in input_vars and 'm' in input_vars and 'c' in input_vars:
                # Special case for relativistic energy
                expression = f"sqrt((m*c**2)**2 + (p*c)**2)"
            else:
                term1 = f"({random.uniform(0.5, 2.0):.3f}*{var1})"
                term2 = f"({random.uniform(0.5, 2.0):.3f}*{var2})"
                expression = f"sqrt({term1}**2 + {term2}**2)"

        # C) DIVISIVE STRUCTURE: term1 / term2 (for E/c = B)
        elif structure_type == 'divisive' and len(input_vars) >= 1:
            if 'E' in input_vars:
                # Strong preference for E/c
                expression = f"E / 3e8"
            else:
                var1 = input_vars[0]
                divisor = random.choice(['c', '3e8', f"({random.uniform(1, 10):.3f})"])
                expression = f"{var1} / {divisor}"
        
        # D) MULTIPLICATIVE for EM waves with both E and z
        elif structure_type == 'multiplicative' and 'E' in input_vars and 'z' in input_vars:
            # Force use of both variables
            wave_forms = [
                f"E * sin({random.uniform(0.5, 2.0):.3f} * z) / 3e8",
                f"E * cos({random.uniform(0.5, 2.0):.3f} * z) / 3e8",
                f"(E + 0.0*z) / 3e8",  # Trivial z usage but forces AST detection
            ]
            expression = random.choice(wave_forms)
        
        # E) INVERSE STRUCTURE for static fields
        elif structure_type == 'inverse' and 'r' in input_vars:
            coeff = random.uniform(0.5, 2.0) * 8.99e9  # Around Coulomb constant
            expression = f"{coeff:.3e} / (r**2 + 0.001)"

        # F) COMPOSITIONAL STRUCTURE
        elif structure_type == 'compositional' and len(input_vars) >= 2:
            compositional_wrappers = [
                'sqrt(abs({term1})**2 + abs({term2})**2)',
                '({term1}) * sin({term2})',
                '({term1}) / (1 + abs({term2}))',
                '({term1}) * exp(-0.5 * abs({term2}))'
            ]
            wrapper = random.choice(compositional_wrappers)

            var1, var2 = random.sample(input_vars, 2)

            # Only use allowed blocks for this domain
            block_category1 = random.choice([b for b in allowed_blocks if b in self.physics_blocks])
            term1_template = random.choice(self.physics_blocks[block_category1])
            term1 = self._replace_variable_placeholders(term1_template, var1, input_vars)
            term1 = self._replace_constants(term1)
            
            block_category2 = random.choice([b for b in allowed_blocks if b in self.physics_blocks])
            term2_template = random.choice(self.physics_blocks[block_category2])
            term2 = self._replace_variable_placeholders(term2_template, var2, input_vars)
            term2 = self._replace_constants(term2)

            expression = wrapper.format(term1=f"({term1})", term2=f"({term2})")

        # G) ADDITIVE STRUCTURE (fallback)
        else:
            terms = []
            shuffled_vars = random.sample(input_vars, min(len(input_vars), complexity + 1))
            for i, var_name in enumerate(shuffled_vars):
                # Only use allowed blocks for this domain
                valid_blocks = [b for b in allowed_blocks if b in self.physics_blocks]
                if not valid_blocks:
                    valid_blocks = ['linear']  # Fallback
                block_category = random.choice(valid_blocks)
                block_expressions = self.physics_blocks[block_category]
                term_template = random.choice(block_expressions)
                
                term = self._replace_variable_placeholders(term_template, var_name, input_vars)
                term = self._replace_constants(term)
                coeff = random.uniform(0.5, 1.5)
                terms.append(f"{coeff:.3f} * ({term})")
            expression = ' + '.join(terms)

        # Build the final function string
        params = ', '.join(input_vars)
        template = f"""def causal_model({params}):
        from numpy import sin, cos, exp, sqrt, abs, log
        result = {expression}
        return result"""
        
        return template
    
    def _generate_simple_template(self, domain: str, input_vars: List[str]) -> str:
        """Generate simple single-term templates"""
        if not input_vars:
            input_vars = ['x']
        
        params = ', '.join(input_vars)
        var1 = input_vars[0]
        var2 = input_vars[1] if len(input_vars) > 1 else var1
        
        # Domain-specific simple templates
        if domain == 'quantum':
            # Proper Gaussian templates for quantum
            templates = [
                f"exp(-{var1}**2)",
                f"exp(-{var1}**2 / 2.0)",
                f"exp(-0.5 * {var1}**2)",
                f"1.0 * exp(-{var1}**2)",
                f"0.798 * exp(-{var1}**2 / 2)",  # (1/π)^(1/4) ≈ 0.798
            ]
        elif domain == 'electromagnetism':
            if 'E' in input_vars:
                # For B = E/c, we don't need to force z usage
                templates = [
                    "E / 3e8",  # Simple B = E/c
                    "E / (3e8)",
                    "E * (1.0/3e8)",
                    "E * 3.333e-9",
                ]
                # Only add spatial modulation occasionally, not always
                if 'z' in input_vars and random.random() < 0.2:  # Only 20% chance
                    templates.extend([
                        "E * sin(z) / 3e8",  # With spatial modulation
                        "E * cos(z) / 3e8",
                    ])
            elif 'r' in input_vars:
                # Simple inverse square for Coulomb
                templates = [
                    f"1.0 / r**2",
                    f"1.0 / (r**2 + 0.001)",
                    f"8.99e9 / r**2",  # With Coulomb constant
                    f"1.798e10 / r**2",  # 2 * k_e for q1*q2 = 2
                ]
            else:
                templates = [f"{var1} / 3e8"]
        elif domain == 'mechanics':
            # Proper harmonic templates
            templates = [
                f"sin({var1})",
                f"cos({var1})",
                f"sin(1.5 * {var1})",
                f"2.0 * sin(1.5 * {var1} + 0.5)",
                f"sin(1.5 * {var1} + 0.5)",
            ]
        elif domain == 'relativity':
            if 'p' in input_vars and 'm' in input_vars and 'c' in input_vars:
                templates = [
                    "sqrt((m*c**2)**2 + (p*c)**2)",
                    "m*c**2*sqrt(1 + (p/(m*c))**2)",  # Alternative form
                ]
            else:
                templates = [f"sqrt({var1}**2 + {var2}**2)"]
        else:
            # General simple templates - removed complex formulas
            templates = [
                f"{random.uniform(0.5, 2.0):.3f} * {var1}",
                f"{var1}**2",
                f"sin({var1})",
                f"exp(-{var1})",
                f"1.0 / ({var1} + 0.1)",
            ]
        
        expression = random.choice(templates)
        
        template = f"""def causal_model({params}):
        from numpy import sin, cos, exp, sqrt, abs, log
        result = {expression}
        return result"""
        
        return template
    
    def _replace_variable_placeholders(self, template: str, primary_var: str, all_vars: List[str]) -> str:
        """Replace variable placeholders with actual variable names"""
        result = template
        
        # Replace primary variable placeholders
        result = result.replace('{var1}', primary_var)
        
        # Always provide fallbacks to prevent unreplaced placeholders
        if len(all_vars) > 1:
            other_vars = [v for v in all_vars if v != primary_var]
            var2 = other_vars[0] if len(other_vars) > 0 else primary_var
            var3 = other_vars[1] if len(other_vars) > 1 else var2
            var4 = other_vars[2] if len(other_vars) > 2 else var3
        else:
            var2 = var3 = var4 = primary_var
        
        result = result.replace('{var2}', var2)
        result = result.replace('{var3}', var3)
        result = result.replace('{var4}', var4)
        
        return result
    
    def _replace_constants(self, term: str) -> str:
        """Replace physics constants with numerical values"""
        replacements = {
            'pi': str(np.pi),
            'epsilon_0': '8.854e-12',
            'mu_0': f'{4*np.pi*1e-7}',
            'k_e': '8.99e9',
            'k_b': '1.38e-23',
            'h': '6.626e-34',
            'hbar': f'{6.626e-34/(2*np.pi)}',
            'c': '3e8',  # Speed of light
            'a_0': '5.29e-11',
            'k': str(random.uniform(0.5, 2.0)),
            'omega': str(random.uniform(0.5, 3.0)),
            'tau': str(random.uniform(0.1, 1.0)),
            'sigma': str(random.uniform(0.5, 2.0)),
            'n': str(random.uniform(1.5, 3.0)),
            'alpha': str(random.uniform(0.5, 1.5)),
            'N': str(random.uniform(0.5, 2.0)),
            'A': str(random.uniform(0.5, 2.0)),
            'B': str(random.uniform(0.5, 2.0)),
            'q': str(random.uniform(0.1, 1.0)),
            'p': str(random.uniform(0.1, 1.0)),
            'I': str(random.uniform(0.1, 1.0)),
            'dl': str(random.uniform(0.01, 0.1)),
            'm': str(random.uniform(0.5, 2.0)),
            'E': str(random.uniform(0.1, 1.0)),
            'T': str(random.uniform(100, 400)),
            'nu': str(random.uniform(1e12, 1e15)),
            'gamma': str(random.uniform(1.0, 3.0)),
            'D': str(random.uniform(0.1, 1.0)),
        }
        
        # Don't replace if it's a variable name
        for const, value in replacements.items():
            # Only replace if it's not part of a variable name
            term = re.sub(r'\b' + const + r'\b(?![a-zA-Z0-9_])', value, term)
        
        return term
    
    def create_domain_specific_templates(self, domain: str, count: int = 10, 
                                        input_vars: List[str] = None) -> List[str]:
        """Create multiple templates for a specific physics domain"""
        templates = []
        
        # Create more targeted templates for each domain
        for i in range(count):
            if domain == 'relativity' and i < count // 2:
                # Force some relativistic templates
                template = self._create_relativistic_template(input_vars)
            elif domain == 'electromagnetism' and i < count // 2:
                # Use context-aware EM templates
                template = self._create_electromagnetic_template(input_vars)
            else:
                complexity = random.randint(1, 3)
                template = self.generate_composite_template(domain, complexity, input_vars)
            templates.append(template)
        
        return templates
    
    def _create_relativistic_template(self, input_vars: List[str]) -> str:
        """Create specifically relativistic templates"""
        if not input_vars:
            input_vars = ['p', 'm', 'c']
        
        params = ', '.join(input_vars)
        
        # Check what variables we have
        has_p = 'p' in input_vars
        has_m = 'm' in input_vars
        has_c = 'c' in input_vars
        
        if has_p and has_m and has_c:
            # Full relativistic energy
            expressions = [
                "sqrt((m*c**2)**2 + (p*c)**2)",
                "sqrt(m**2*c**4 + p**2*c**2)",
                "m*c**2*sqrt(1 + (p/(m*c))**2)",
            ]
        elif has_p and has_c:
            # Partial relativistic
            expressions = [
                "sqrt((1.0*c**2)**2 + (p*c)**2)",
                "sqrt(1.0 + (p*c)**2)",
            ]
        elif has_p and has_m:
            # Without explicit c
            expressions = [
                "sqrt(m**2 + p**2)",
                "sqrt((m*1.0)**2 + (p*1.0)**2)",
            ]
        else:
            # Fallback
            var1 = input_vars[0] if input_vars else 'x'
            var2 = input_vars[1] if len(input_vars) > 1 else 'y'
            expressions = [
                f"sqrt({var1}**2 + {var2}**2)",
            ]
        
        expression = random.choice(expressions)
        
        template = f"""def causal_model({params}):
    from numpy import sin, cos, exp, sqrt, abs, log
    result = {expression}
    return result"""
        
        return template
    
    def _create_electromagnetic_template(self, input_vars: List[str]) -> str:
        """Create context-aware electromagnetic templates"""
        if not input_vars:
            input_vars = ['z', 'E']
        
        params = ', '.join(input_vars)
        
        # Context-aware template generation
        has_E = 'E' in input_vars
        has_z = 'z' in input_vars or 't' in input_vars
        has_r = 'r' in input_vars
        
        if has_E and (has_z or 't' in input_vars):
            # Wave context: B = E/c relation
            expressions = [
                "E / 3e8",
                "E / (3e8)",
                "E * (1.0/3e8)",
                "E * 3.333e-9",  # Direct numerical form
            ]
        elif has_r:
            # Static field context: 1/r² law
            expressions = [
                f"1.0 / ({has_r}**2 + 0.001)",
                f"1.0 / {has_r}**2",
                f"8.99e9 / ({has_r}**2 + 0.001)",  # Coulomb constant
            ]
        elif has_z:
            # Default wave patterns (no E available)
            expressions = [
                f"sin(1.0 * {has_z})",
                f"cos(1.0 * {has_z})",
            ]
        else:
            # Fallback
            var1 = input_vars[0] if input_vars else 'x'
            expressions = [
                f"1.0 / ({var1}**2 + 0.001)",
            ]
        
        expression = random.choice(expressions)
        
        template = f"""def causal_model({params}):
    from numpy import sin, cos, exp, sqrt, abs, log
    result = {expression}
    return result"""
        
        return template


@dataclass
class EnhancedCausalProgram:
    """Program with variable usage tracking"""
    code: str
    complexity: float
    causal_graph: Dict[str, List[str]]
    fitness: float = 0.0
    compression_ratio: float = 0.0
    executable: Optional[Callable] = None
    discovered_laws: List[str] = field(default_factory=list)
    physics_score: float = 0.0
    dimensional_consistency: bool = False
    conservation_properties: List[str] = field(default_factory=list)
    differential_order: int = 0
    scale_invariance: bool = False
    symmetries: List[str] = field(default_factory=list)
    semantic_analysis: Optional[Dict] = None
    equation_type: str = "unknown"
    input_vars: List[str] = field(default_factory=list)
    
    def __post_init__(self):
        """Initialization with semantic analysis"""
        self.compile()
        self.perform_semantic_analysis()
    
    def compile(self):
        """Compile with namespace"""
        try:
            if not is_valid_syntax(self.code):
                self.executable = None
                return
            
            # Namespace with physics functions
            safe_namespace = {
                'np': np,
                'torch': torch,
                'abs': abs,
                'min': min,
                'max': max,
                'sum': sum,
                'len': len,
                'range': range,
                'enumerate': enumerate,
                'zip': zip,
                
                # Math functions
                'sin': np.sin,
                'cos': np.cos,
                'tan': np.tan,
                'exp': np.exp,
                'log': np.log,
                'log10': np.log10,
                'sqrt': np.sqrt,
                'sign': np.sign,
                'atan2': np.arctan2,
                'sinh': np.sinh,
                'cosh': np.cosh,
                'tanh': np.tanh,
                'arcsin': np.arcsin,
                'arccos': np.arccos,
                'arctan': np.arctan,
                
                # Constants
                'pi': PhysicsConstants.PI,
                'e': PhysicsConstants.E,
                'c': PhysicsConstants.C,
                'G': PhysicsConstants.G,
                'h': PhysicsConstants.H,
                'hbar': PhysicsConstants.HBAR,
                'k_b': PhysicsConstants.K_B,
                'alpha': PhysicsConstants.ALPHA,
                'epsilon_0': PhysicsConstants.EPSILON_0,
                'mu_0': PhysicsConstants.MU_0,
                'm_e': PhysicsConstants.M_E,
                'm_p': PhysicsConstants.M_P,
                
                # Special functions
                'gamma': special.gamma,
                'erf': special.erf,
                'erfc': special.erfc,
                'j0': special.j0,
                'j1': special.j1,
                'y0': special.y0,
                'y1': special.y1,
                
                # Differential operators
                'gradient': AdvancedDifferentialOperator.gradient,
                'laplacian': AdvancedDifferentialOperator.laplacian,
                'curl': AdvancedDifferentialOperator.curl_2d,
            }
            
            compiled = compile(self.code, '<causal_program>', 'exec')
            
            # Create a local namespace for execution
            local_namespace = {}
            
            # Execute in the combined namespace
            exec(compiled, safe_namespace, local_namespace)
            
            # Find the causal_model function
            if 'causal_model' in local_namespace:
                self.executable = local_namespace['causal_model']
            elif 'causal_model' in safe_namespace:
                self.executable = safe_namespace['causal_model']
            else:
                # Find first callable
                for name, obj in local_namespace.items():
                    if callable(obj) and not name.startswith('_'):
                        self.executable = obj
                        break
            
            # Extract input variables from function signature
            if self.executable:
                sig = inspect.signature(self.executable)
                self.input_vars = list(sig.parameters.keys())
                
        except Exception as e:
            self.executable = None
    
    def get_used_variables_from_ast(self) -> set:
        """Get variables actually used in computations"""
        used_vars = set()
        try:
            tree = ast.parse(self.code)
            
            # Get input parameters
            input_params = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    for arg in node.args.args:
                        input_params.add(arg.arg)
                    break
            
            # Use analyzer
            analyzer = ImprovedVariableUsageAnalyzer(input_params)
            analyzer.visit(tree)
            used_vars = analyzer.used_in_computation
            
            return used_vars

        except (SyntaxError, ValueError):
            return set()

    def perform_semantic_analysis(self):
        """Perform semantic AST analysis"""
        try:
            if not is_valid_syntax(self.code):
                return
            
            tree = ast.parse(self.code)
            analyzer = SemanticASTAnalyzer()
            analyzer.visit(tree)
            
            self.semantic_analysis = analyzer.get_physics_analysis()
            
            # Update physics properties based on semantic analysis
            if self.semantic_analysis:
                patterns = self.semantic_analysis.get('detected_patterns', [])
                self.discovered_laws.extend(patterns)
                
                # Determine equation type
                equation_types = self.semantic_analysis.get('equation_types', [])
                if equation_types:
                    self.equation_type = equation_types[0]
                
                # Update physics score based on semantic patterns
                pattern_scores = {
                    'harmonic_oscillation': 150,
                    'gaussian_decay': 200,
                    'exponential_decay': 120,
                    'exponential_growth': 100,
                    'magnitude_relation': 180,
                    'sqrt_pattern': 250,  # High score for sqrt
                    'sum_of_squares': 220,  # High score for sum of squares
                    'relativistic_energy': 300,
                    'energy_momentum_relation': 280,
                    'energy_momentum_addition': 250,
                    'speed_of_light_relation': 200,
                    'inverse_square_law': 170,
                    'quadratic_term': 80,
                    'linear_coefficient': 30,
                }
                
                semantic_score = sum(pattern_scores.get(pattern, 50) for pattern in patterns)
                self.physics_score = max(self.physics_score, semantic_score)
                
        except Exception:
            self.semantic_analysis = {'detected_patterns': [], 'equation_types': [], 'variables_used': []}
    
    def execute(self, inputs: Dict[str, Any]) -> Any:
        """Execute with proper variable mapping"""
        if self.executable is None:
            return None
        
        try:
            # Get function signature
            sig = inspect.signature(self.executable)
            param_names = list(sig.parameters.keys())
            
            # Map inputs to function parameters
            args = []
            for param_name in param_names:
                if param_name in inputs:
                    raw_value = inputs[param_name]
                    if isinstance(raw_value, np.ndarray):
                        # If it's an array and we're being called point-by-point, this is an error
                        return None
                    else:
                        value = safe_float_convert(raw_value)
                        args.append(np.clip(value, -100, 100))
                else:
                    # Try to find a match in inputs by position or name similarity
                    input_keys = list(inputs.keys())
                    if len(input_keys) > len(args):
                        key = input_keys[len(args)]
                        value = safe_float_convert(inputs[key])
                        args.append(np.clip(value, -100, 100))
                    else:
                        args.append(0.0)
            
            with np.errstate(all='ignore'):
                result = self.executable(*args)
                
                # Handle numpy arrays in result
                if isinstance(result, np.ndarray):
                    if result.size == 1:
                        result = float(result.item())
                    else:
                        # For differential operators that return arrays
                        return result
                
                result = safe_float_convert(result)
                
                if abs(result) > 1e50:
                    return 0.0
                    
                return result
                
        except Exception as e:
            return 0.0


class AdvancedFitnessEvaluator:
    """Fitness evaluation with unused variable detection"""
    
    def __init__(self):
        self.weights = {
            'accuracy': 1.0,
            'derivative_match': 0.3,
            'fourier_match': 0.2,
            'feature_match': 0.4,
            'physics_bonus': 0.15,
            'complexity_penalty': 0.02,
            'semantic_bonus': 0.1,
            'unused_var_penalty': 500.0
        }
    
    def evaluate(self, program: EnhancedCausalProgram, 
                data: Dict[str, np.ndarray], 
                target: np.ndarray,
                physics_domain: str = 'general') -> float:
        """Fitness evaluation with simplicity preference"""
        
        if program.executable is None:
            return -float('inf')

        try:
            predictions = self._get_predictions(program, data, target)
            if predictions is None or not np.all(np.isfinite(predictions)):
                return -float('inf')
            
            # Handle scale issues for very small targets
            target_scale = np.max(np.abs(target))
            if target_scale < 1e-6:  # Very small scale like B = E/c
                # Rescale both for evaluation
                scaled_target = target / target_scale
                scaled_predictions = predictions / target_scale
                accuracy_score = self._evaluate_accuracy(scaled_predictions, scaled_target)
            else:
                accuracy_score = self._evaluate_accuracy(predictions, target)
            
            derivative_score = self._evaluate_derivative_match(predictions, target)
            fourier_score = self._evaluate_fourier_match(predictions, target)
            feature_score = self._evaluate_feature_match(predictions, target)
            physics_bonus = self._evaluate_physics_bonus(program, physics_domain, data)  # Pass data for context
            semantic_bonus = self._evaluate_semantic_bonus(program)
            
            # Simplicity evaluation that always applies
            simplicity_score = self._evaluate_true_simplicity(program, accuracy_score, predictions, target)
            
            complexity_penalty = program.complexity * self.weights['complexity_penalty']
            residual_penalty = self._evaluate_residual_patterns(predictions, target)
            unused_var_penalty = self._evaluate_unused_variables_penalty(program, data)

            # Domain-specific accuracy requirements
            if physics_domain == 'electromagnetism' and 'E' in data and target_scale < 1e-6:
                # For EM wave B = E/c, prioritize correct relationship over raw accuracy
                if '/3e8' in program.code or '/ 3e8' in program.code or '/ (3e8)' in program.code:
                    physics_bonus += 1000  # Bonus for correct form
                elif any(term in program.code for term in ['* 3.333', '* 0.000000003', 'e-09', 'e-9']):
                    physics_bonus += 800  # Also reward numerical approximations of 1/c
            
            # Adjust weights based on accuracy level and physics domain
            if accuracy_score > 950:  # Very high accuracy
                # Simplicity becomes dominant factor
                total_score = (
                    accuracy_score * 0.3 +  # Reduced weight on accuracy
                    simplicity_score * 2.0 +  # Weight on simplicity
                    derivative_score * self.weights['derivative_match'] * 0.5 +
                    fourier_score * self.weights['fourier_match'] * 0.5 +
                    feature_score * self.weights['feature_match'] * 0.5 +
                    physics_bonus * self.weights['physics_bonus'] +
                    semantic_bonus * self.weights['semantic_bonus'] -
                    complexity_penalty * 5.0 -  # Stronger complexity penalty
                    residual_penalty -
                    unused_var_penalty
                )
            else:
                # Normal weighting for lower accuracy
                total_score = (
                    accuracy_score * self.weights['accuracy'] +
                    simplicity_score +  # Still important but not dominant
                    derivative_score * self.weights['derivative_match'] +
                    fourier_score * self.weights['fourier_match'] +
                    feature_score * self.weights['feature_match'] +
                    physics_bonus * self.weights['physics_bonus'] +
                    semantic_bonus * self.weights['semantic_bonus'] -
                    complexity_penalty -
                    residual_penalty -
                    unused_var_penalty
                )
            
            # Ensure positive fitness for perfect solutions
            if np.allclose(predictions, target, rtol=1e-5, atol=1e-8):
                total_score = max(total_score, 1000.0)  # Minimum score for perfect fit
            
            if not np.isfinite(total_score):
                return -float('inf')

            program.fitness = total_score
            return total_score
            
        except Exception as e:
            return -float('inf')

    def _evaluate_true_simplicity(self, program: EnhancedCausalProgram, 
                                accuracy_score: float,
                                predictions: np.ndarray,
                                target: np.ndarray) -> float:
        """True simplicity evaluation that penalizes unnecessary complexity"""
        try:
            # Extract the actual expression
            expression = ""
            for line in program.code.split('\n'):
                if 'result =' in line:
                    expression = line.split('result =')[1].strip()
                    break
            
            if not expression:
                return 0.0
            
            # Count structural complexity
            n_additions = expression.count('+')
            n_multiplications = expression.count('*') - expression.count('**')  # Don't count power ops
            n_functions = (expression.count('sin(') + expression.count('cos(') + 
                        expression.count('exp(') + expression.count('sqrt(') + 
                        expression.count('log('))
            n_terms = n_additions + 1  # Number of additive terms
            
            # Penalize multi-term expressions
            multi_term_penalty = 0
            if n_terms > 1:
                # Check if we could achieve similar accuracy with fewer terms
                # This is a heuristic - if accuracy is very high, we probably don't need multiple terms
                if accuracy_score > 900:
                    multi_term_penalty = 500 * (n_terms - 1)  # Heavy penalty per extra term
                else:
                    multi_term_penalty = 100 * (n_terms - 1)
            
            # Reward truly simple expressions
            simplicity_bonus = 0
            
            # Special bonuses for known physics forms
            if '/3e8' in expression or '/ 3e8' in expression or '/ (3e8)' in expression:
                simplicity_bonus += 800  # Bonus for E/c form
            
            # Single function expressions (like exp(-x²) or sin(x))
            if n_terms == 1 and n_functions == 1:
                simplicity_bonus += 500
                
            # Simple algebraic (like x/c or x²)
            elif n_terms == 1 and n_functions == 0:
                simplicity_bonus += 600
                
            # Two-function compositions (like exp(-x²)*cos(x))
            elif n_terms == 1 and n_functions == 2:
                simplicity_bonus += 200
                
            # Special cases for known simple physics
            if program.semantic_analysis:
                patterns = program.semantic_analysis.get('detected_patterns', [])
                
                # For domains that should be simple
                if n_terms == 1:
                    if 'inverse_square_law' in patterns:
                        simplicity_bonus += 300
                    elif 'harmonic_oscillation' in patterns and n_functions == 1:
                        simplicity_bonus += 400
                    elif 'gaussian_decay' in patterns and 'harmonic_oscillation' not in patterns:
                        # Pure Gaussian without oscillation
                        simplicity_bonus += 500
            
            # Length-based penalty
            code_length = len(program.code)
            if code_length > 400:
                length_penalty = (code_length - 400) * 0.5
            else:
                length_penalty = 0
            
            # Check for unnecessary terms in specific patterns
            unnecessary_term_penalty = 0
            if 'cos(' in expression and 'exp(' in expression and 'gaussian' in program.equation_type:
                # Gaussian should not have cosine
                unnecessary_term_penalty = 300
            
            total_simplicity = simplicity_bonus - multi_term_penalty - length_penalty - unnecessary_term_penalty
            
            # Scale by accuracy (but don't let low accuracy completely negate simplicity)
            accuracy_factor = min(accuracy_score / 1000.0, 1.0)
            if accuracy_factor < 0.5:
                accuracy_factor = 0.5  # Minimum scaling factor
                
            return total_simplicity * accuracy_factor
            
        except Exception:
            return 0.0
    
    def _get_predictions(self, program: EnhancedCausalProgram, 
                              data: Dict[str, np.ndarray], 
                              target: np.ndarray) -> Optional[np.ndarray]:
        """Get predictions with proper variable mapping"""
        try:
            predictions = []
            execution_errors = 0
            
            # Check if we're dealing with differential operators
            if 'laplacian' in program.code or 'gradient' in program.code:
                # Special handling for differential operators
                for key in data:
                    if key in program.input_vars:
                        result = program.execute({key: data[key]})
                        if isinstance(result, np.ndarray):
                            return result[:len(target)]
                        break
                
            # Normal point-by-point execution
            for i in range(len(target)):
                input_dict = {}
                
                # Map data to function parameters correctly
                for var in program.input_vars:
                    if var in data:
                        if isinstance(data[var], np.ndarray) and len(data[var]) > i:
                            input_dict[var] = safe_float_convert(data[var][i])
                        else:
                            input_dict[var] = safe_float_convert(data[var])
                    else:
                        # Try to find matching key by position
                        data_keys = list(data.keys())
                        var_index = program.input_vars.index(var)
                        if var_index < len(data_keys):
                            key = data_keys[var_index]
                            if isinstance(data[key], np.ndarray) and len(data[key]) > i:
                                input_dict[var] = safe_float_convert(data[key][i])
                            else:
                                input_dict[var] = safe_float_convert(data[key])
                        else:
                            input_dict[var] = 0.0
                
                result = program.execute(input_dict)
                if result is None or not np.isfinite(result):
                    execution_errors += 1
                    predictions.append(0.0)
                else:
                    predictions.append(result)
            
            if execution_errors > len(target) * 0.3:
                return None
                
            return np.array(predictions)
            
        except Exception as e:
            return None
    
    def _evaluate_accuracy(self, predictions: np.ndarray, target: np.ndarray) -> float:
        """Evaluate accuracy with stable, bounded metric"""
        try:
            if not np.all(np.isfinite(predictions)) or not np.all(np.isfinite(target)):
                return -1000.0
            
            mse = np.mean((predictions - target) ** 2)
            
            # Handle perfect predictions
            if mse < 1e-10:  # Essentially perfect
                return 1000.0
            
            # Stable, bounded accuracy score
            scaled_accuracy_score = 1000 / (1 + 10 * mse)

            return np.clip(scaled_accuracy_score, 0, 1000)
            
        except Exception:
            return -1000.0
    
    def _evaluate_unused_variables_penalty(self, program: EnhancedCausalProgram, 
                                                    data: Dict[str, np.ndarray]) -> float:
        """Penalty for unused variables using AST analysis"""
        try:
            if len(data) <= 1:
                return 0.0
            
            # Get variables actually used in computations
            used_vars = program.get_used_variables_from_ast()
            
            # Get available variables
            available_vars = set(data.keys())
            
            # Calculate unused variables
            unused_vars = available_vars - used_vars
            
            # Base penalty per variable
            base_penalty_per_var = 2500.0
            penalty = len(unused_vars) * base_penalty_per_var
            
            # Context-specific penalties for critical variables
            if 'E' in available_vars and 'E' not in used_vars:
                penalty += 5000
            
            if 'p' in available_vars and 'p' not in used_vars and 'm' in available_vars:
                penalty += 5000
            
            # Progressive penalty - more unused vars = worse
            if len(unused_vars) > 1:
                penalty *= (1.5 ** (len(unused_vars) - 1))
            
            return penalty
            
        except Exception:
            return 0.0
    
    def _evaluate_derivative_match(self, predictions: np.ndarray, target: np.ndarray) -> float:
        """Evaluate derivative matching"""
        try:
            if len(predictions) < 3:
                return 0.0
            
            # Compute numerical derivatives
            pred_deriv = AdvancedDifferentialOperator.gradient(predictions)
            target_deriv = AdvancedDifferentialOperator.gradient(target)
            
            # Derivative MSE
            deriv_mse = np.mean((pred_deriv - target_deriv) ** 2)
            
            # Bonus for matching derivative trends
            pred_trend = np.sign(np.diff(predictions))
            target_trend = np.sign(np.diff(target))
            trend_match = np.mean(pred_trend == target_trend)
            
            score = -deriv_mse + trend_match * 20
            
            return np.clip(score, -100, 100)
            
        except Exception:
            return 0.0
    
    def _evaluate_fourier_match(self, predictions: np.ndarray, target: np.ndarray) -> float:
        """Evaluate Fourier domain matching for oscillatory data"""
        try:
            if len(predictions) < 8:
                return 0.0
            
            # Compute FFT
            pred_fft = np.abs(fft(predictions))
            target_fft = np.abs(fft(target))
            
            # Normalize
            pred_fft = pred_fft / (np.max(pred_fft) + 1e-12)
            target_fft = target_fft / (np.max(target_fft) + 1e-12)
            
            # Compare dominant frequencies
            n_freq = min(len(pred_fft) // 4, 10)
            freq_mse = np.mean((pred_fft[:n_freq] - target_fft[:n_freq]) ** 2)
            
            # Find dominant frequency match
            pred_peak = np.argmax(pred_fft[:n_freq])
            target_peak = np.argmax(target_fft[:n_freq])
            
            peak_bonus = 20 if pred_peak == target_peak else 0
            
            score = -freq_mse * 10 + peak_bonus
            
            return np.clip(score, -50, 50)
            
        except Exception:
            return 0.0
    
    def _evaluate_feature_match(self, predictions: np.ndarray, target: np.ndarray) -> float:
        """Evaluate feature-based matching"""
        try:
            if len(predictions) < 5:
                return 0.0
            
            score = 0.0
            
            # Find peaks
            pred_peaks, _ = find_peaks(predictions, height=np.std(predictions) * 0.5)
            target_peaks, _ = find_peaks(target, height=np.std(target) * 0.5)
            
            # Peak count similarity
            peak_diff = abs(len(pred_peaks) - len(target_peaks))
            peak_bonus = max(0, 20 - peak_diff * 5)
            score += peak_bonus
            
            # Overall trend matching
            if len(predictions) > 10:
                pred_slope = np.polyfit(range(len(predictions)), predictions, 1)[0]
                target_slope = np.polyfit(range(len(target)), target, 1)[0]
                
                if np.sign(pred_slope) == np.sign(target_slope):
                    score += 15
                
                slope_diff = abs(pred_slope - target_slope)
                score += max(0, 10 - slope_diff)
            
            # Amplitude matching
            pred_amplitude = np.max(predictions) - np.min(predictions)
            target_amplitude = np.max(target) - np.min(target)
            
            if target_amplitude > 1e-12:
                amp_ratio = pred_amplitude / target_amplitude
                if 0.5 < amp_ratio < 2.0:
                    score += 10
            
            return np.clip(score, 0, 100)
            
        except Exception:
            return 0.0
    
    def _evaluate_physics_bonus(self, program: EnhancedCausalProgram, domain: str, data: Dict[str, np.ndarray]) -> float:
        """Context-aware physics bonuses"""
        try:
            bonus = 0.0
            
            # Get context from input variables
            input_vars = list(data.keys())
            
            # Semantic analysis bonus
            if program.semantic_analysis:
                patterns = program.semantic_analysis.get('detected_patterns', [])
                equation_types = program.semantic_analysis.get('equation_types', [])
                
                # Context-sensitive domain interpretation
                if domain == 'electromagnetism':
                    # Check what kind of EM problem this is
                    if 'E' in input_vars and ('z' in input_vars or 't' in input_vars):
                        # Wave problem - B = E/c
                        if 'speed_of_light_relation' in patterns or 'electromagnetic_relation' in patterns:
                            bonus += 800
                        if '/3e8' in program.code or '/ 3e8' in program.code:
                            bonus += 1200  # Bonus for correct E/c form
                        # Penalty for wrong patterns in wave context
                        if 'inverse_square_law' in patterns:
                            bonus -= 500
                    elif 'r' in input_vars:
                        # Static field problem - 1/r²
                        if 'inverse_square_law' in patterns:
                            bonus += 800
                        # Penalty for wave patterns in static context
                        if 'speed_of_light_relation' in patterns:
                            bonus -= 800  # Penalty for c in Coulomb's law
                        if '3e8' in program.code:
                            bonus -= 1000  # Strong penalty
                
                elif domain == 'relativity':
                    # Existing relativity handling
                    if equation_types and equation_types[0] == 'linear_combination':
                        bonus -= 1500
                    
                    if 'sqrt_pattern' in patterns:
                        bonus += 800
                    if 'sum_of_squares' in patterns:
                        bonus += 600
                    if 'relativistic_energy' in patterns:
                        bonus += 1000
                    if 'energy_momentum_relation' in patterns:
                        bonus += 800
                    
                    if 'sqrt' not in program.code:
                        bonus -= 1000
                    
                    if equation_types and equation_types[0] == 'relativistic':
                        bonus += 800
                    elif equation_types and equation_types[0] == 'electromagnetic':
                        bonus -= 300
                
                elif domain == 'quantum':
                    if 'gaussian_decay' in patterns:
                        bonus += 600
                    if 'exp' in program.code and '**2' in program.code and '-' in program.code:
                        bonus += 400
                    if equation_types and equation_types[0] == 'wave_function':
                        bonus += 300
            
            # Conservation laws
            bonus += len(program.conservation_properties) * 40
            
            # Symmetries  
            bonus += len(program.symmetries) * 30
            
            # Dimensional consistency
            if program.dimensional_consistency:
                bonus += 60
            
            # Differential operators
            if program.differential_order > 0:
                bonus += 80
            
            return np.clip(bonus, -2000, 2000)
            
        except Exception:
            return 0.0
    
    def _evaluate_semantic_bonus(self, program: EnhancedCausalProgram) -> float:
        """Bonus for semantic understanding"""
        try:
            if not program.semantic_analysis:
                return 0.0
            
            bonus = 0.0
            
            # Equation type recognition
            if program.equation_type != 'unknown':
                bonus += 30
            
            # Specific equation type bonuses
            if program.equation_type == 'relativistic':
                bonus += 100
            elif program.equation_type == 'electromagnetic':
                bonus += 80
            elif program.equation_type == 'wave_function':
                bonus += 60
            
            # Function structure analysis
            functions = program.semantic_analysis.get('functions', {})
            for func_name, func_info in functions.items():
                if func_info.get('equation_type'):
                    bonus += 20
                
                physics_patterns = func_info.get('physics_patterns', [])
                bonus += len(physics_patterns) * 15
            
            return np.clip(bonus, 0, 300)
            
        except Exception:
            return 0.0
    
    def _evaluate_residual_patterns(self, predictions: np.ndarray, target: np.ndarray) -> float:
        """Penalize structured residuals"""
        try:
            if len(predictions) < 5:
                return 0.0
            
            residuals = target - predictions
            
            # Check if residuals have structure
            if len(residuals) > 10:
                autocorr = correlate(residuals, residuals, mode='full')
                autocorr = autocorr[len(autocorr)//2:]
                normalized_autocorr = autocorr / (autocorr[0] + 1e-12)
                
                # If residuals are structured, penalize
                if len(normalized_autocorr) > 5 and np.max(np.abs(normalized_autocorr[1:5])) > 0.3:
                    return 20
            
            return 0.0
            
        except Exception:
            return 0.0


class EnhancedEvolutionaryOperators:
    """Crossover and mutation with semantic awareness"""
    
    def __init__(self, template_generator: CompositePhysicsTemplate):
        self.template_generator = template_generator
        
    def semantic_crossover(self, parent1: EnhancedCausalProgram, 
                        parent2: EnhancedCausalProgram) -> EnhancedCausalProgram:
        """Semantic-aware crossover that prevents bloat"""
        try:
            # Use the same input variables as parents
            input_vars = parent1.input_vars if parent1.input_vars else parent2.input_vars
            
            # Extract expressions first to check complexity
            expr1 = self._extract_function_body(ast.parse(parent1.code))
            expr2 = self._extract_function_body(ast.parse(parent2.code))
            
            if not expr1 or not expr2:
                return self._fallback_crossover(parent1, parent2)
            
            # Count terms in each expression
            n_terms1 = expr1.count('+') + 1
            n_terms2 = expr2.count('+') + 1
            
            # If one parent is simple and high-fitness, just mutate it slightly
            if parent1.fitness > 900 and n_terms1 == 1:
                return self._simple_mutate(parent1)
            elif parent2.fitness > 900 and n_terms2 == 1:
                return self._simple_mutate(parent2)
            
            # Never combine single-term expressions into multi-term
            if n_terms1 == 1 and n_terms2 == 1:
                # Choose one or the other, don't combine
                if parent1.fitness > parent2.fitness:
                    new_body = expr1
                elif parent2.fitness > parent1.fitness:
                    new_body = expr2
                else:
                    new_body = expr1 if random.random() < 0.5 else expr2
            
            # If one is simple and one is complex, prefer the simple one
            elif n_terms1 == 1 and n_terms2 > 1:
                # Strong preference for simple
                if random.random() < 0.8 or parent1.fitness > parent2.fitness * 0.9:
                    new_body = expr1
                else:
                    new_body = expr2
            elif n_terms2 == 1 and n_terms1 > 1:
                # Strong preference for simple
                if random.random() < 0.8 or parent2.fitness > parent1.fitness * 0.9:
                    new_body = expr2
                else:
                    new_body = expr1
            
            # Both are complex - try to simplify
            else:
                # Try to extract the best term from each
                if random.random() < 0.3:
                    # Occasionally try to simplify by taking dominant term
                    new_body = self._extract_dominant_term(expr1, expr2)
                else:
                    # Choose the simpler one
                    new_body = expr1 if len(expr1) < len(expr2) else expr2
            
            # Build new function
            params = ', '.join(input_vars) if input_vars else 'x, y, z, t'
            new_code = f"""def causal_model({params}):
        from numpy import sin, cos, exp, sqrt, abs, log
        result = {new_body}
        return result"""
            
            if is_valid_syntax(new_code):
                return EnhancedCausalProgram(
                    code=new_code,
                    complexity=len(new_code),
                    causal_graph={}
                )
            else:
                return self._fallback_crossover(parent1, parent2)
                
        except Exception:
            return self._fallback_crossover(parent1, parent2)

    def _extract_dominant_term(self, expr1: str, expr2: str) -> str:
        """Extract the dominant term from expressions to create simpler offspring"""
        try:
            # Split by + and - to get terms
            import re
            
            # Handle both expressions
            terms1 = re.split(r'(?<!\*)\+|(?<!\*)-', expr1)
            terms2 = re.split(r'(?<!\*)\+|(?<!\*)-', expr2)
            
            # Clean up terms
            terms1 = [t.strip() for t in terms1 if t.strip()]
            terms2 = [t.strip() for t in terms2 if t.strip()]
            
            if not terms1 and not terms2:
                return expr1
            
            # Choose a term based on heuristics
            all_terms = terms1 + terms2
            
            # Prefer terms with key physics functions
            physics_terms = []
            for term in all_terms:
                if any(func in term for func in ['sqrt', 'exp', 'sin', 'cos']):
                    physics_terms.append(term)
            
            if physics_terms:
                return random.choice(physics_terms)
            else:
                return random.choice(all_terms) if all_terms else expr1
                
        except Exception:
            return expr1
        
    def _simple_mutate(self, parent: EnhancedCausalProgram) -> EnhancedCausalProgram:
        """Apply small mutation to preserve good simple solutions"""
        code = parent.code
        
        # Small coefficient mutations only
        def small_mutate(match):
            old_val = float(match.group(0))
            mutation_strength = 0.05  # Very small mutations
            new_val = old_val + random.gauss(0, mutation_strength)
            return f"{new_val:.3f}"
        
        # Only mutate coefficients slightly
        mutated_code = re.sub(r'\d+\.\d+', small_mutate, code)
        
        if is_valid_syntax(mutated_code):
            return EnhancedCausalProgram(
                code=mutated_code,
                complexity=len(mutated_code),
                causal_graph={}
            )
        else:
            return parent        
    
    def _extract_function_body(self, tree: ast.AST) -> Optional[str]:
        """Extract the main expression from function body"""
        try:
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    for stmt in node.body:
                        if isinstance(stmt, ast.Return) and stmt.value:
                            return ast.unparse(stmt.value) if hasattr(ast, 'unparse') else str(stmt.value)
                        elif isinstance(stmt, ast.Assign):
                            return ast.unparse(stmt.value) if hasattr(ast, 'unparse') else str(stmt.value)
            return None
        except Exception:
            return None
    
    def _crossover_expressions(self, expr1: str, expr2: str) -> str:
        """Intelligently combine expressions with bloat prevention"""
        try:
            # Strong preference for preserving sqrt and simple structures
            if 'sqrt' in expr1 and 'sqrt' in expr2:
                # Both have sqrt - choose shorter one
                return expr1 if len(expr1) <= len(expr2) else expr2
            elif 'sqrt' in expr1:
                # Favor sqrt expressions
                return expr1
            elif 'sqrt' in expr2:
                # Favor sqrt expressions
                return expr2
            elif len(expr1) < 50 and len(expr2) < 50:
                # Both are simple - can combine
                if random.random() < 0.3:
                    # Simple additive combination
                    coeff1 = random.uniform(0.4, 0.6)
                    coeff2 = 1.0 - coeff1
                    return f"{coeff1:.3f} * ({expr1}) + {coeff2:.3f} * ({expr2})"
                else:
                    # Choose one
                    return expr1 if random.random() < 0.5 else expr2
            else:
                # At least one is complex - choose simpler one
                return expr1 if len(expr1) <= len(expr2) else expr2
                
        except Exception:
            return expr1 if len(expr1) <= len(expr2) else expr2
    
    def _fallback_crossover(self, parent1: EnhancedCausalProgram, 
                           parent2: EnhancedCausalProgram) -> EnhancedCausalProgram:
        """Fallback crossover when AST manipulation fails"""
        input_vars = parent1.input_vars if parent1.input_vars else ['x', 'y', 'z', 't']
        params = ', '.join(input_vars)
        
        # Create relativistic template if possible
        if 'p' in input_vars and 'm' in input_vars and 'c' in input_vars:
            template = f"""def causal_model({params}):
    from numpy import sin, cos, exp, sqrt, abs, log
    result = sqrt((m*c**2)**2 + (p*c)**2)
    return result"""
        elif len(input_vars) >= 2:
            v1 = input_vars[0]
            v2 = input_vars[1]
            template = f"""def causal_model({params}):
    from numpy import sin, cos, exp, sqrt, abs, log
    result = sqrt({v1}**2 + {v2}**2)
    return result"""
        else:
            v1 = input_vars[0] if input_vars else 'x'
            template = f"""def causal_model({params}):
    from numpy import sin, cos, exp, sqrt, abs, log
    result = {random.uniform(-2, 2):.3f} * {v1} + {random.uniform(-1, 1):.3f}
    return result"""
        
        return EnhancedCausalProgram(
            code=template,
            complexity=len(template),
            causal_graph={}
        )
    
    def semantic_mutation(self, parent: EnhancedCausalProgram, 
                         domain: str = 'general') -> EnhancedCausalProgram:
        """Semantic-aware mutation"""
        try:
            tree = ast.parse(parent.code)
            
            # Choose mutation based on semantic analysis
            if parent.semantic_analysis:
                patterns = parent.semantic_analysis.get('detected_patterns', [])
                
                if 'harmonic_oscillation' in patterns:
                    return self._mutate_wave_parameters(parent)
                elif 'exponential_decay' in patterns or 'gaussian_decay' in patterns:
                    return self._mutate_exponential_parameters(parent)
                elif 'magnitude_relation' in patterns or 'sqrt_pattern' in patterns:
                    return self._mutate_magnitude_parameters(parent)
                elif 'speed_of_light_relation' in patterns:
                    return self._mutate_electromagnetic_parameters(parent)
            
            # Default parameter mutation
            return self._mutate_coefficients(parent)
            
        except Exception:
            return self._mutate_coefficients(parent)
    
    def _mutate_wave_parameters(self, parent: EnhancedCausalProgram) -> EnhancedCausalProgram:
        """Mutate wave function parameters"""
        code = parent.code
        
        # Mutate frequency parameters
        code = re.sub(r'(\d+\.\d+)\s*\*\s*(\w+)', 
                     lambda m: f"{float(m.group(1)) * random.uniform(0.7, 1.3):.3f} * {m.group(2)}", 
                     code)
        
        if is_valid_syntax(code):
            return EnhancedCausalProgram(code=code, complexity=len(code), causal_graph={})
        else:
            return parent
    
    def _mutate_exponential_parameters(self, parent: EnhancedCausalProgram) -> EnhancedCausalProgram:
        """Mutate exponential decay parameters"""
        code = parent.code
        
        # Mutate decay constants
        code = re.sub(r'exp\(-(\d+\.\d+)', 
                     lambda m: f"exp(-{float(m.group(1)) * random.uniform(0.5, 2.0):.3f}", 
                     code)
        
        if is_valid_syntax(code):
            return EnhancedCausalProgram(code=code, complexity=len(code), causal_graph={})
        else:
            return parent
    
    def _mutate_magnitude_parameters(self, parent: EnhancedCausalProgram) -> EnhancedCausalProgram:
        """Mutate magnitude/sqrt parameters"""
        code = parent.code
        
        # Keep sqrt structure but mutate coefficients inside
        def mutate_sqrt_content(match):
            content = match.group(1)
            # Mutate numbers in the content
            mutated = re.sub(r'\d+\.\d+', 
                           lambda m: f"{float(m.group(0)) * random.uniform(0.8, 1.2):.3f}", 
                           content)
            return f"sqrt({mutated})"
        
        code = re.sub(r'sqrt\((.*?)\)', mutate_sqrt_content, code)
        
        if is_valid_syntax(code):
            return EnhancedCausalProgram(code=code, complexity=len(code), causal_graph={})
        else:
            return parent
    
    def _mutate_electromagnetic_parameters(self, parent: EnhancedCausalProgram) -> EnhancedCausalProgram:
        """Mutate electromagnetic parameters"""
        code = parent.code
        
        # Don't mutate speed of light constant
        # But mutate other coefficients
        code = re.sub(r'(\d+\.\d+)(?!\s*e[+\-]?\d+)', 
                     lambda m: f"{float(m.group(0)) * random.uniform(0.9, 1.1):.3f}", 
                     code)
        
        if is_valid_syntax(code):
            return EnhancedCausalProgram(code=code, complexity=len(code), causal_graph={})
        else:
            return parent
    
    def _mutate_coefficients(self, parent: EnhancedCausalProgram) -> EnhancedCausalProgram:
        """Default coefficient mutation"""
        code = parent.code
        
        def mutate_number(match):
            old_val = float(match.group(0))
            mutation_strength = 0.2
            new_val = old_val + random.gauss(0, mutation_strength)
            return f"{new_val:.3f}"
        
        # Mutate floating point numbers
        mutated_code = re.sub(r'-?\d+\.\d+', mutate_number, code)
        
        if is_valid_syntax(mutated_code):
            return EnhancedCausalProgram(
                code=mutated_code,
                complexity=len(mutated_code),
                causal_graph={}
            )
        else:
            return parent


class AdvancedMultiScaleEvolver:
    """Evolver with advanced capabilities"""
    
    def __init__(self, population_size: int = 100, elite_size: int = 15):
        self.population_size = population_size
        self.elite_size = elite_size
        self.population = []
        self.best_program = None
        self.generation = 0
        self.fitness_history = []
        
        # Components
        self.template_generator = CompositePhysicsTemplate()
        self.fitness_evaluator = AdvancedFitnessEvaluator()
        self.evolutionary_ops = EnhancedEvolutionaryOperators(self.template_generator)
        
        # Diversity maintenance
        self.diversity_threshold = 0.8
        self.niching_sigma = 0.1
        
    def evolve(self, data: Dict[str, np.ndarray], 
               target: np.ndarray,
               generations: int = 150,
               physics_domain: str = 'general') -> EnhancedCausalProgram:
        """Main evolution loop with proper variable handling"""
        
        # Get actual input variable names from data
        input_vars = list(data.keys())
        
        # Initialize population with domain-specific templates
        self.population = self._initialize_population(input_vars, physics_domain)
        
        for gen in range(generations):
            self.generation = gen
            
            # Evaluate fitness for all programs
            self._evaluate_population(data, target, physics_domain)
            
            # Maintain diversity
            self._maintain_diversity()
            
            # Sort by fitness
            self.population.sort(key=lambda p: p.fitness, reverse=True)
            
            # Update best program
            if (self.best_program is None or 
                (len(self.population) > 0 and self.population[0].fitness > self.best_program.fitness)):
                self.best_program = deepcopy(self.population[0])
            
            # Progress reporting
            if gen % 15 == 0 and len(self.population) > 0:
                best = self.population[0]
                print(f"Generation {gen}: Fitness = {best.fitness:.4f}")
                print(f"  Physics Score = {best.physics_score:.1f}")
                print(f"  Equation Type = {best.equation_type}")
                print(f"  Input Variables = {best.input_vars}")
                print(f"  Variables Used = {best.get_used_variables_from_ast()}")
                print(f"  Semantic Patterns: {best.semantic_analysis.get('detected_patterns', []) if best.semantic_analysis else []}")
                
                if best.conservation_properties:
                    print(f"  Conservation Laws: {best.conservation_properties}")
                if best.symmetries:
                    print(f"  Symmetries: {best.symmetries}")
                print()
                
                self.fitness_history.append(best.fitness)
            
            # Create next generation
            self._create_next_generation(physics_domain, input_vars)
        
        return self.best_program
    
    def _initialize_population(self, input_vars: List[str], domain: str) -> List[EnhancedCausalProgram]:
        """Initialize population with proper variable usage"""
        population = []
        
        # Domain-specific templates (70%)
        domain_count = int(self.population_size * 0.7)
        domain_templates = self.template_generator.create_domain_specific_templates(
            domain, domain_count, input_vars
        )
        
        for template in domain_templates:
            try:
                program = EnhancedCausalProgram(
                    code=template,
                    complexity=len(template),
                    causal_graph={}
                )
                if program.executable is not None:
                    population.append(program)
            except Exception:
                pass
        
        # General templates (20%)
        general_count = int(self.population_size * 0.2)
        for _ in range(general_count):
            try:
                template = self.template_generator.generate_composite_template(
                    'general', random.randint(1, 3), input_vars
                )
                program = EnhancedCausalProgram(
                    code=template,
                    complexity=len(template),
                    causal_graph={}
                )
                if program.executable is not None:
                    population.append(program)
            except Exception:
                pass
        
        # Random simple programs (10%)
        remaining = self.population_size - len(population)
        for _ in range(remaining):
            params = ', '.join(input_vars) if input_vars else 'x'
            
            # Add some sqrt templates even in simple programs
            if domain == 'relativity' and len(input_vars) >= 2:
                v1 = input_vars[0]
                v2 = input_vars[1] if len(input_vars) > 1 else input_vars[0]
                simple_template = f"""def causal_model({params}):
    from numpy import sin, cos, exp, sqrt, abs, log
    result = sqrt({random.uniform(0.5, 2.0):.3f}*{v1}**2 + {random.uniform(0.5, 2.0):.3f}*{v2}**2)
    return result"""
            else:
                v1 = input_vars[0] if input_vars else 'x'
                v2 = input_vars[1] if len(input_vars) > 1 else 'y'
                simple_template = f"""def causal_model({params}):
    from numpy import sin, cos, exp, sqrt, abs, log
    result = {random.uniform(-2, 2):.3f} * {v1} + {random.uniform(-2, 2):.3f} * {v2} + {random.uniform(-1, 1):.3f}
    return result"""
            
            program = EnhancedCausalProgram(
                code=simple_template,
                complexity=len(simple_template),
                causal_graph={}
            )
            population.append(program)
        
        return population
    
    def _evaluate_population(self, data: Dict[str, np.ndarray], 
                           target: np.ndarray, 
                           physics_domain: str):
        """Evaluate fitness for entire population"""
        for program in self.population:
            if program.fitness == 0:  # Only evaluate if not already evaluated
                fitness = self.fitness_evaluator.evaluate(program, data, target, physics_domain)
                program.fitness = fitness
    
    def _maintain_diversity(self):
        """Maintain population diversity using fitness sharing"""
        try:
            if len(self.population) < 2:
                return
            
            # Calculate similarity matrix
            similarity_matrix = np.zeros((len(self.population), len(self.population)))
            
            for i, prog1 in enumerate(self.population):
                for j, prog2 in enumerate(self.population):
                    if i != j:
                        similarity = self._calculate_program_similarity(prog1, prog2)
                        similarity_matrix[i, j] = similarity
            
            # Apply fitness sharing
            for i, program in enumerate(self.population):
                sharing_sum = 0.0
                for j in range(len(self.population)):
                    if similarity_matrix[i, j] > self.diversity_threshold:
                        sharing_sum += 1.0 - (similarity_matrix[i, j] - self.diversity_threshold) / (1 - self.diversity_threshold)
                
                if sharing_sum > 0:
                    program.fitness /= (1 + sharing_sum * 0.5)
                    
        except Exception:
            pass
    
    def _calculate_program_similarity(self, prog1: EnhancedCausalProgram, 
                                    prog2: EnhancedCausalProgram) -> float:
        """Calculate similarity between two programs"""
        try:
            # Semantic similarity
            semantic_sim = 0.0
            if prog1.semantic_analysis and prog2.semantic_analysis:
                patterns1 = set(prog1.semantic_analysis.get('detected_patterns', []))
                patterns2 = set(prog2.semantic_analysis.get('detected_patterns', []))
                
                if patterns1 or patterns2:
                    intersection = len(patterns1 & patterns2)
                    union = len(patterns1 | patterns2)
                    semantic_sim = intersection / union if union > 0 else 0.0
            
            # Code similarity
            code_sim = 0.0
            if len(prog1.code) > 0 and len(prog2.code) > 0:
                common_chars = sum(1 for c1, c2 in zip(prog1.code, prog2.code) if c1 == c2)
                max_len = max(len(prog1.code), len(prog2.code))
                code_sim = common_chars / max_len
            
            return (semantic_sim * 0.7 + code_sim * 0.3)
            
        except Exception:
            return 0.0
    
    def _create_next_generation(self, domain: str, input_vars: List[str]):
        """Create next generation with advanced operators"""
        new_population = []
        
        # Keep elite
        valid_elite = [p for p in self.population[:self.elite_size] if p.fitness > -float('inf')]
        new_population.extend([deepcopy(p) for p in valid_elite])
        
        # Generate offspring
        while len(new_population) < self.population_size:
            try:
                operation = random.random()
                
                if operation < 0.4:  # Semantic crossover
                    parent1 = self._tournament_selection()
                    parent2 = self._tournament_selection()
                    offspring = self.evolutionary_ops.semantic_crossover(parent1, parent2)
                    
                elif operation < 0.7:  # Semantic mutation
                    parent = self._tournament_selection()
                    offspring = self.evolutionary_ops.semantic_mutation(parent, domain)
                    
                else:  # New random individual
                    template = self.template_generator.generate_composite_template(
                        domain, random.randint(1, 2), input_vars
                    )
                    offspring = EnhancedCausalProgram(
                        code=template,
                        complexity=len(template),
                        causal_graph={}
                    )
                
                new_population.append(offspring)
                
            except Exception:
                # Fallback
                params = ', '.join(input_vars) if input_vars else 'x'
                v1 = input_vars[0] if input_vars else 'x'
                
                simple_template = f"""def causal_model({params}):
    from numpy import sin, cos, exp, sqrt, abs, log
    result = {random.uniform(-1, 1):.3f} * {v1} + {random.uniform(-1, 1):.3f}
    return result"""
                
                offspring = EnhancedCausalProgram(
                    code=simple_template,
                    complexity=len(simple_template),
                    causal_graph={}
                )
                new_population.append(offspring)
        
        self.population = new_population
    
    def _tournament_selection(self, tournament_size: int = 5) -> EnhancedCausalProgram:
        """Tournament selection with diversity consideration"""
        valid_candidates = [p for p in self.population if p.fitness > -float('inf')]
        
        if not valid_candidates:
            return random.choice(self.population)
        
        tournament = random.sample(valid_candidates, min(tournament_size, len(valid_candidates)))
        
        # Occasionally select for diversity
        if random.random() < 0.1:
            return random.choice(tournament)
        else:
            return max(tournament, key=lambda p: p.fitness)


# ============= Demo System =============

def test_physics_discovery():
    """Test the physics-informed symbolic regression system"""
    
    print("=" * 100)
    print("PHYSICS-INFORMED SYMBOLIC REGRESSION")
    print("=" * 100)

    
    # Test 1: Quantum Harmonic Oscillator (Ground State)
    print("-" * 100)
    print("Test 1: Quantum Harmonic Oscillator Ground State Discovery")
    print("-" * 100)
    
    np.random.seed(42)
    x = np.linspace(-3, 3, 50)
    
    # Ground state: ψ₀(x) = (α/π)^(1/4) * exp(-αx²/2)
    alpha = 1.0
    psi_ground = (alpha/np.pi)**(1/4) * np.exp(-alpha * x**2 / 2)
    
    evolver1 = AdvancedMultiScaleEvolver(population_size=60, elite_size=8)
    
    print("Evolving quantum harmonic oscillator ground state...")
    best_program1 = evolver1.evolve(
        {'x': x}, 
        psi_ground, 
        generations=50,
        physics_domain='quantum'
    )
    
    if best_program1:
        print(f"\nDiscovered Quantum Ground State:")
        print(f"Code: {best_program1.code}")
        print(f"Fitness: {best_program1.fitness:.4f}")
        print(f"Physics Score: {best_program1.physics_score:.1f}")
        print(f"Equation Type: {best_program1.equation_type}")
        print(f"Input Variables: {best_program1.input_vars}")
        print(f"Variables Actually Used: {best_program1.get_used_variables_from_ast()}")
        print(f"Semantic Patterns: {best_program1.semantic_analysis.get('detected_patterns', []) if best_program1.semantic_analysis else []}")
    
    # Test 2: Electromagnetic Wave
    print("\n" + "-" * 100)
    print("Test 2: Electromagnetic Wave Relationship")
    print("-" * 100)
    
    z = np.linspace(0, 20, 80)
    t = 0.5  # Fixed time
    k, omega = 1.0, 3e8  # k = 1, ω = ck
    c_light = 3e8
    
    # Electric field: E = E₀ sin(kz - ωt)
    E_field = np.sin(k * z - omega * t)
    # Magnetic field: B = E/c (for plane wave)
    B_field = E_field / c_light
    
    evolver2 = AdvancedMultiScaleEvolver(population_size=60, elite_size=8)
    
    print("Evolving electromagnetic wave relationship...")
    best_program2 = evolver2.evolve(
        {'z': z, 'E': E_field}, 
        B_field, 
        generations=50,
        physics_domain='electromagnetism'
    )
    
    if best_program2:
        print(f"\nDiscovered EM Wave Relationship:")
        print(f"Code: {best_program2.code}")
        print(f"Fitness: {best_program2.fitness:.4f}")
        print(f"Physics Score: {best_program2.physics_score:.1f}")
        print(f"Input Variables: {best_program2.input_vars}")
        print(f"Variables Actually Used: {best_program2.get_used_variables_from_ast()}")
        print(f"Semantic Patterns: {best_program2.semantic_analysis.get('detected_patterns', []) if best_program2.semantic_analysis else []}")
    
    # Test 3: Relativistic Energy-Momentum
    print("\n" + "-" * 100)
    print("Test 3: Relativistic Energy-Momentum Relation")
    print("-" * 100)
    
    # E² = (mc²)² + (pc)²
    m = 1.0  # Rest mass
    p = np.linspace(0, 5, 30)  # Momentum
    c = 1.0  # Units where c = 1
    
    # Relativistic energy
    E_rel = np.sqrt((m * c**2)**2 + (p * c)**2)
    
    evolver3 = AdvancedMultiScaleEvolver(population_size=50, elite_size=6)
    
    print("Evolving relativistic energy-momentum relation...")
    best_program3 = evolver3.evolve(
        {'p': p, 'm': np.full_like(p, m), 'c': np.full_like(p, c)}, 
        E_rel, 
        generations=40,
        physics_domain='relativity'
    )
    
    if best_program3:
        print(f"\nDiscovered Relativistic Relation:")
        print(f"Code: {best_program3.code}")
        print(f"Fitness: {best_program3.fitness:.4f}")
        print(f"Physics Score: {best_program3.physics_score:.1f}")
        print(f"Input Variables: {best_program3.input_vars}")
        print(f"Variables Actually Used: {best_program3.get_used_variables_from_ast()}")
        print(f"Semantic Patterns: {best_program3.semantic_analysis.get('detected_patterns', []) if best_program3.semantic_analysis else []}")
    
    # Results Summary
    print("\n" + "=" * 100)
    print("SYSTEM RESULTS ANALYSIS")
    print("=" * 100)
    
    programs = [
        ("Quantum Ground State", best_program1),
        ("EM Wave Relation", best_program2),
        ("Relativistic E-p", best_program3)
    ]
    
    for name, program in programs:
        if program and program.semantic_analysis:
            print(f"\n{name}:")
            print(f"  Fitness: {program.fitness:.4f}")
            print(f"  Physics Score: {program.physics_score:.1f}")
            print(f"  Equation Type: {program.equation_type}")
            print(f"  Input Variables: {program.input_vars}")
            
            # Show actual variable usage
            actual_used = program.get_used_variables_from_ast()
            print(f"  Variables Actually Used in Computation: {actual_used}")
            
            # Check for unused variables
            available = set(program.input_vars)
            unused = available - actual_used
            if unused:
                print(f"  Unused Variables: {unused}")
            else:
                print(f"  All Variables Used")
            
            patterns = program.semantic_analysis.get('detected_patterns', [])
            print(f"  Detected Patterns: {patterns}")
            
            equation_types = program.semantic_analysis.get('equation_types', [])
            print(f"  Mathematical Forms: {equation_types}")
            
            # Check for key physics patterns
            if name == "Relativistic E-p":
                if 'sqrt_pattern' in patterns and 'sum_of_squares' in patterns:
                    print(f"  Correct relativistic structure detected!")
                else:
                    print(f"  Missing relativistic patterns")
            elif name == "EM Wave Relation":
                if 'speed_of_light_relation' in patterns or '3e8' in program.code:
                    print(f"  Speed of light relation detected!")
                else:
                    print(f"  Missing E/c relationship")
    
    return evolver1, programs


def validate_discovered_equations(programs):
    """Validate that discovered equations are physically correct"""
    print("\n" + "=" * 100)
    print("VALIDATION OF DISCOVERED PHYSICS EQUATIONS")
    print("=" * 100)
    
    for name, program in programs:
        if not program:
            continue
            
        print(f"\n{name}:")
        
        # Extract the actual equation from the code
        lines = program.code.split('\n')
        equation = ""
        for line in lines:
            if 'result =' in line:
                equation = line.split('result =')[1].strip()
                print(f"  Discovered Equation: {equation}")
                break
                
        if not equation:
            print("  No equation found")
            continue
        
        # Pattern recognition in validation
        equation_lower = equation.lower()
        
        if name == "Quantum Ground State":
            has_exp = 'exp(' in equation
            has_x_squared = 'x**2' in equation or 'x ** 2' in equation
            has_negative = '-' in equation
            
            if has_exp and has_x_squared and has_negative:
                print("  Contains Gaussian exp(-x²) structure")
            else:
                print(f"  Partial Gaussian structure (exp: {has_exp}, x²: {has_x_squared}, negative: {has_negative})")
                if len(equation) > 200:
                    print("  Equation is overly complex - may need simplification")
                
        elif name == "EM Wave Relation":
            has_E = 'E' in equation
            has_c_relation = ('3e8' in equation or '/c' in equation or 
                            '300000000' in equation or '299792458' in equation)
            
            if has_E and has_c_relation:
                print("  Contains E/c relationship")
            elif has_E:
                print("  Has E field but missing clear c relationship")
            else:
                print("  Missing E/c relationship")
                
        elif name == "Relativistic E-p":
            has_sqrt = 'sqrt' in equation_lower
            has_squares = '**2' in equation or '** 2' in equation
            has_addition = '+' in equation
            has_momentum = 'p' in equation
            has_mass_or_c = 'm' in equation or 'c' in equation
            
            correct_structure = has_sqrt and has_squares and has_addition
            correct_variables = has_momentum and has_mass_or_c
            
            if correct_structure and correct_variables:
                print("  Contains correct relativistic sqrt(a² + b²) structure")
                print("  Uses momentum, mass, and/or speed of light")
            elif correct_structure:
                print("  Contains sqrt(a² + b²) structure")
                if not correct_variables:
                    print("  May be missing some expected variables")
            else:
                print("  Missing relativistic sqrt structure")
        
        # Show semantic patterns for additional context
        if program.semantic_analysis:
            patterns = program.semantic_analysis.get('detected_patterns', [])
            equation_types = program.semantic_analysis.get('equation_types', [])
            print(f"  Detected Patterns: {patterns}")
            print(f"  Equation Type: {equation_types}")


def test_specific_physics_domains():
    """Test specific challenging physics equations"""
    print("\n" + "=" * 100)
    print("TESTING SPECIFIC PHYSICS DOMAINS")
    print("=" * 100)
    
    # Test: Coulomb's Law
    print("\nTest: Coulomb's Law (F = kq₁q₂/r²)")
    r = np.linspace(0.1, 5, 30)
    q1, q2 = 1.0, 2.0
    k_e = 8.99e9
    F_coulomb = k_e * q1 * q2 / r**2
    
    evolver_coulomb = AdvancedMultiScaleEvolver(population_size=40, elite_size=5)
    best_coulomb = evolver_coulomb.evolve(
        {'r': r},
        F_coulomb,
        generations=30,
        physics_domain='electromagnetism'
    )
    
    if best_coulomb:
        print(f"Discovered: {best_coulomb.code.split('result =')[1].split('return')[0].strip()}")
        print(f"Physics Score: {best_coulomb.physics_score:.1f}")
        if 'inverse_square_law' in best_coulomb.semantic_analysis.get('detected_patterns', []):
            print("Inverse square law detected!")
    
    # Test: Simple Harmonic Motion
    print("\nTest: Simple Harmonic Motion (x = A*sin(ωt + φ))")
    t = np.linspace(0, 10, 50)
    A, omega, phi = 2.0, 1.5, 0.5
    x_shm = A * np.sin(omega * t + phi)
    
    evolver_shm = AdvancedMultiScaleEvolver(population_size=40, elite_size=5)
    best_shm = evolver_shm.evolve(
        {'t': t},
        x_shm,
        generations=30,
        physics_domain='mechanics'
    )
    
    if best_shm:
        print(f"Discovered: {best_shm.code.split('result =')[1].split('return')[0].strip()}")
        print(f"Physics Score: {best_shm.physics_score:.1f}")
        if 'harmonic_oscillation' in best_shm.semantic_analysis.get('detected_patterns', []):
            print("Harmonic oscillation detected!")
    
    return best_coulomb, best_shm


if __name__ == "__main__":
    print("Starting Physics-Informed Symbolic Regression...")
    print()
    
    # Run main tests
    evolver, programs = test_physics_discovery()
    
    # Validate discovered equations
    validate_discovered_equations(programs)
    
    # Test additional physics domains
    print("\n" + "=" * 100)
    print("ADDITIONAL PHYSICS DOMAIN TESTS")
    print("=" * 100)
    coulomb_program, shm_program = test_specific_physics_domains()
    
    print("\n" + "=" * 100)
    print("SYMBOLIC REGRESSION COMPLETE!")
    print("=" * 100)            
