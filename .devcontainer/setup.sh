#!/usr/bin/env bash
#
# Provision the Codespace: the jPipe compiler (plus its Java 25 / Graphviz runtime)
# and the pinned Python environment. Run once, by onCreateCommand.
set -euo pipefail

# Version used only by the fallback install path below.
JPIPE_VERSION="2.3.1"

log() { echo "[setup] $*"; }

# Step 1 - jPipe compiler, from the McSCert PPA. The .deb depends on
#          openjdk-25-jre-headless and graphviz, so apt pulls the native
#          toolchain along with it.
install_jpipe_from_ppa() {
    sudo apt-get install -y software-properties-common
    sudo add-apt-repository -y ppa:mcscert/ppa
    sudo apt-get update
    sudo apt-get install -y jpipe
}

# Fallback - the release tarball ships jpipe.jar plus a launcher whose @@JAVA@@ and
# @@PREFIX@@ placeholders the packaging channel substitutes at install time. Both
# runtime dependencies are in the Ubuntu archive, so this needs no PPA at all.
install_jpipe_from_release() {
    local url="https://github.com/jpipe-mcscert/jpipe-compiler/releases/download/v${JPIPE_VERSION}/jpipe-${JPIPE_VERSION}.tar.gz"
    sudo apt-get install -y openjdk-25-jre-headless graphviz
    curl -fsSL "$url" | sudo tar xz -C /opt
    sudo sed -i "s|@@JAVA@@|$(command -v java)|; s|@@PREFIX@@|/opt/jpipe-${JPIPE_VERSION}|" \
        "/opt/jpipe-${JPIPE_VERSION}/jpipe"
    sudo ln -sf "/opt/jpipe-${JPIPE_VERSION}/jpipe" /usr/local/bin/jpipe
}

log "installing the jPipe compiler"
sudo apt-get update
if ! install_jpipe_from_ppa; then
    log "PPA install failed - falling back to the GitHub release tarball"
    install_jpipe_from_release
fi

# Step 2 - Python environment, exactly as pinned in the committed Pipfile.lock
#          (scikit-learn, pandas, pytest, and jpipe-runner). pipenv itself comes
#          from the python feature's toolsToInstall, already on PATH.
log "installing the Python environment"
export PIPENV_VENV_IN_PROJECT=1
pipenv sync --dev --python "$(command -v python3)"

# Step 3 - prove the toolchain in the creation log
log "verifying"
jpipe doctor
pipenv run python -c "import sklearn, pandas; print('scikit-learn', sklearn.__version__, '/ pandas', pandas.__version__)"
log "ready"
