# Correct the path set by pyenchant's conda activation script on macOS.
if [ "${PYENCHANT_LIBRARY_PATH:-}" = "$CONDA_PREFIX/lib/libenchant-2.so" ] && \
   [ -f "$CONDA_PREFIX/lib/libenchant-2.dylib" ]; then
    export PYENCHANT_LIBRARY_PATH="$CONDA_PREFIX/lib/libenchant-2.dylib"
fi
