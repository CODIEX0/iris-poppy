param(
    [Parameter(Mandatory = $true)]
    [string]$DockerNamespace,

    [string]$ImageName = "digital-iris-ollama-models",
    [string]$Tag = "latest",
    [switch]$IncludeExtraModels
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Image = "$DockerNamespace/$ImageName`:$Tag"

Push-Location $Root
try {
    if ($IncludeExtraModels) {
        Get-Content models/ollama-core-models.txt, models/ollama-extra-models.txt |
            Set-Content models/.ollama-selected-models.txt
        $dockerfile = @"
FROM ollama/ollama:latest
COPY models/.ollama-selected-models.txt /tmp/ollama-selected-models.txt
COPY scripts/pull-ollama-models.sh /usr/local/bin/pull-ollama-models.sh
RUN chmod +x /usr/local/bin/pull-ollama-models.sh && /usr/local/bin/pull-ollama-models.sh /tmp/ollama-selected-models.txt
EXPOSE 11434
ENTRYPOINT ["/bin/ollama"]
CMD ["serve"]
"@
        Set-Content Dockerfile.ollama-selected -Value $dockerfile -Encoding utf8
        docker build -f Dockerfile.ollama-selected -t $Image .
    }
    else {
        docker build -f Dockerfile.ollama-models -t $Image .
    }

    docker push $Image
    Write-Host "Published $Image"
}
finally {
    Remove-Item models/.ollama-selected-models.txt -ErrorAction SilentlyContinue
    Remove-Item Dockerfile.ollama-selected -ErrorAction SilentlyContinue
    Pop-Location
}