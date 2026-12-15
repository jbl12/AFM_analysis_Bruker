# AFM_analysis_Bruker
AFM raw image compiling and data analysis for the Bruker MultiMode and Dimension series AFM

Can be used to do:
1. Compile the AFM raw file from Bruker AFM (.000/.001/... files) using `nanoscope` and save the compiled file as a npy file (requires Python 2.7.8 - 3.11.4)
2. Load the previously compiled raw file without using `nanoscope` (supports Python version both <= and > 3.11.4)
3. PSD analysis
4. ACF analysis
5. Ripple wavelength determined via PSD (isotropic/anisotropic)
6. RMS roughness calculation
7. Section analysis
8. Slope distribution analysis (V2)

- V1: only for isotropic features (should be archived now, but it has lighter weight than V2)
- V2: works for both anisotropic and isotropic features with more advanced analysis features
