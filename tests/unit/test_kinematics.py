"""
Unit tests for kinematics module
"""
import pytest
import numpy as np
from polaris_ml.kinematics import FourBarKinematics, LinkageParameters

def test_linkage_parameters():
    """Test LinkageParameters creation"""
    params = LinkageParameters(
        link1=75.0, link2=150.0, link3=100.0, link4=175.0
    )
    assert params.link1 == 75.0
    assert params.link2 == 150.0
    assert params.link3 == 100.0
    assert params.link4 == 175.0

def test_fourbar_creation():
    """Test FourBarKinematics creation"""
    params = LinkageParameters(
        link1=75.0, link2=150.0, link3=100.0, link4=175.0
    )
    kinematics = FourBarKinematics(params)
    assert kinematics.params == params

def test_forward_kinematics():
    """Test forward kinematics calculation"""
    params = LinkageParameters(
        link1=75.0, link2=150.0, link3=100.0, link4=175.0
    )
    kinematics = FourBarKinematics(params)
    
    # Test valid configuration
    result = kinematics.forward_kinematics(0.0)
    assert 'valid' in result
    assert 'end_effector_pos' in result
    
    if result['valid']:
        assert len(result['end_effector_pos']) == 2  # [x, y]
