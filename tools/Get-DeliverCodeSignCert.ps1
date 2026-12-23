
param (
    [string]$CertPath = $(Join-Path -Path $PSScriptRoot -ChildPath "certs/WTBTS-code-signing.crt"),
    [string]$CrlSiteLink = "http://crl.jw.org/CertData/CodeSigningData/WTBTS-code-signing.crt"
)

# Download the cert 
Invoke-WebRequest -Uri $CrlSiteLink `
  -OutFile $CertPath
