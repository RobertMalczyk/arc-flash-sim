SetFactory("OpenCASCADE");
// Metres; ideal cylinder envelope, Li 2017, Fig. 8. Axis chosen +x.
Cylinder(1) = {0, 0, 0, 0.80, 0, 0, 0.35};
Physical Volume("envelope") = {1};
