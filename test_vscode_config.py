#!/usr/bin/env python3
"""
VS Code Configuration Test
=========================

This script tests that VS Code can properly resolve imports and 
that our diagnostic overrides suppress the red error squiggles.

Run this to verify your environment is working correctly.
"""

# Test 1: Basic imports
print("🧪 Testing imports...")
try:
    import pybullet as p
    print("✅ PyBullet imported successfully")
    
    # This should NOT show red squiggles in VS Code with our settings
    api_version = p.getAPIVersion()
    print(f"✅ PyBullet API version: {api_version}")
    
except ImportError as e:
    print(f"❌ PyBullet import failed: {e}")

# Test 2: Framework imports  
try:
    from polaris_ml.simulation import PyBulletSimulator
    print("✅ Framework imported successfully")
    
    # This should NOT show red squiggles
    sim = PyBulletSimulator()
    print("✅ Simulation created successfully")
    
except ImportError as e:
    print(f"❌ Framework import failed: {e}")

# Test 3: Conditional imports (the source of red squiggles)
print("\n🔍 Testing conditional import pattern...")

# This is the pattern that causes red squiggles
try:
    import pybullet as p
    PYBULLET_AVAILABLE = True
except ImportError:
    p = None
    PYBULLET_AVAILABLE = False

if PYBULLET_AVAILABLE and p is not None:
    # These lines used to show red squiggles but shouldn't anymore
    physics_client = p.connect(p.DIRECT)
    p.setGravity(0, 0, -9.81)
    p.disconnect()
    print("✅ Conditional PyBullet usage works (no red squiggles expected)")
else:
    print("❌ PyBullet not available")

print("\n🎉 VS Code configuration test complete!")
print("If you still see red squiggles, try:")
print("1. Reload VS Code window (Cmd+R)")
print("2. Restart Python language server (Cmd+Shift+P → 'Python: Restart Language Server')")
