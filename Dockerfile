# ---- Stage 1: Builder ----
FROM fedora:43 AS builder

RUN dnf update -y && dnf install -y \
    git automake gcc gcc-c++ libtool wget \
    fftw-devel openblas-devel cfitsio-devel plplot-devel \
    libcurl-devel python3-devel python3.14-pip python3.14-cython \
    wcslib-devel gsl-devel \
    && dnf clean all && rm -rf /var/cache/dnf

RUN ln -sf /usr/bin/python3.14 /usr/bin/python && \
    ln -sf /usr/bin/pip3.14 /usr/bin/pip

WORKDIR /root

# Build all C tools in one layer, then clean sources and strip binaries
RUN git clone -b feature/multi-seeing-class-star https://github.com/smeingast/sextractor.git && \
    cd sextractor && git checkout 92c4243fc8a9210461d43163d73a05b72a7aa215 && \
    ./autogen.sh && ./configure --enable-openblas && make -j"$(nproc)" && make install && \
    cd /root && git clone https://github.com/astromatic/scamp.git && \
    cd scamp && git checkout 83475300f2ce5a1647c78d2899c92b10f8a61c4d && ./autogen.sh && ./configure --enable-openblas --enable-plplot && make -j"$(nproc)" && make install && \
    cd /root && git clone https://github.com/astromatic/psfex.git && \
    cd psfex && git checkout 25a586d16ba02d7ac06956e64d4e60ab85ed276c && ./autogen.sh && ./configure --enable-openblas --enable-plplot && make -j"$(nproc)" && make install && \
    cd /root && git clone https://github.com/astromatic/skymaker.git && \
    cd skymaker && git checkout 534967bae04f1bdd305836f04eea1d3ae1d59d9c && ./autogen.sh && CFLAGS="-O2 -std=gnu17" ./configure && make -j"$(nproc)" && make install && \
    cd /root && git clone https://github.com/astromatic/swarp.git && \
    cd swarp && git checkout 2f7e8b62a2ff78fa1dbd5d964cca7467f6e1966e && ./autogen.sh && ./configure && make -j"$(nproc)" && make install && \
    cd /root && rm -rf sextractor scamp psfex skymaker swarp && \
    (find /usr/local/bin -type f -executable -exec strip {} + 2>/dev/null || true) && \
    (find /usr/local/lib -name '*.so*' -exec strip --strip-unneeded {} + 2>/dev/null || true) && \
    ldconfig

# Install Python package
COPY . /root/vircampype
RUN pip install --no-cache-dir /root/vircampype


# ---- Stage 2: Dev (use with: docker build --target=dev .) ----
FROM builder AS dev

RUN dnf install -y python3.14-ipython ImageMagick && \
    git clone https://github.com/granttremblay/eso_fits_tools.git && \
    cd eso_fits_tools && make && cp dfits fitsort /usr/bin/ && \
    cd /root && rm -rf eso_fits_tools && \
    dnf clean all && rm -rf /var/cache/dnf

WORKDIR /root/vircampype
RUN pip install --no-cache-dir -e .
WORKDIR /home


# ---- Stage 3: Runtime (default) ----
FROM fedora:43

RUN dnf update -y && dnf install -y --setopt=install_weak_deps=False \
    fftw-libs openblas-threads cfitsio plplot libcurl wcslib gsl \
    python3.14 fpack rsync procps-ng \
    && dnf clean all && rm -rf /var/cache/dnf/* /tmp/* /var/tmp/*

RUN ln -sf /usr/bin/python3.14 /usr/bin/python

# Copy compiled C tools, shared libraries, and Python packages from builder
COPY --from=builder /usr/local/ /usr/local/
RUN ldconfig

# Create entry-point wrapper
RUN printf '#!/usr/bin/env python\nfrom vircampype.pipeline.worker import main\nraise SystemExit(main())\n' \
    > /usr/bin/vircampype && chmod +x /usr/bin/vircampype

WORKDIR /home

# Commit of this image's vircampype (.git is not copied); products record it as PROCCOMM
ARG VIRCAMPYPE_COMMIT=unknown
ENV VIRCAMPYPE_COMMIT=${VIRCAMPYPE_COMMIT}
