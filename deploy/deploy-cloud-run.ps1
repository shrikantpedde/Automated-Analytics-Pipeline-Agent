param(
    [Parameter(Mandatory = $true)]
    [string]$ProjectId,
    [Parameter(Mandatory = $true)]
    [string]$Region
)

$ErrorActionPreference = "Stop"
$repository = "datapilot"
$image = "$Region-docker.pkg.dev/$ProjectId/$repository/datapilot-ai:$([DateTime]::UtcNow.ToString('yyyyMMddHHmmss'))"
$manifestPath = Join-Path ([IO.Path]::GetTempPath()) "datapilot-cloud-run-$([guid]::NewGuid().ToString('N')).yaml"

gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com --project $ProjectId
if ($LASTEXITCODE -ne 0) { throw "Could not enable required Google Cloud APIs." }

gcloud artifacts repositories describe $repository --location $Region --project $ProjectId 2>$null
if ($LASTEXITCODE -ne 0) {
    gcloud artifacts repositories create $repository --repository-format docker --location $Region --project $ProjectId
    if ($LASTEXITCODE -ne 0) { throw "Could not create the Artifact Registry repository." }
}

gcloud builds submit . --tag $image --project $ProjectId
if ($LASTEXITCODE -ne 0) { throw "Cloud Build did not produce the DataPilot image." }

try {
    $manifest = (Get-Content -LiteralPath (Join-Path $PSScriptRoot "cloud-run.yaml") -Raw).Replace("IMAGE_PLACEHOLDER", $image)
    [IO.File]::WriteAllText($manifestPath, $manifest, [Text.UTF8Encoding]::new($false))
    gcloud run services replace $manifestPath --region $Region --project $ProjectId
    if ($LASTEXITCODE -ne 0) { throw "Cloud Run service replacement failed." }
} finally {
    Remove-Item -LiteralPath $manifestPath -Force -ErrorAction SilentlyContinue
}
