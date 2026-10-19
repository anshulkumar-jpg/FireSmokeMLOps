# Starts the local MongoDB used by AutoMLOps (installs portable build on first run).
param([string]$Root = "$env:USERPROFILE\mongodb", [int]$Port = 27017)
$mongod = Get-ChildItem "$Root" -Recurse -Filter mongod.exe -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $mongod) {
  New-Item -ItemType Directory -Force $Root | Out-Null
  $zip = "$Root\mongo.zip"
  Invoke-WebRequest "https://fastdl.mongodb.org/windows/mongodb-windows-x86_64-7.0.14.zip" -OutFile $zip -UseBasicParsing
  Expand-Archive $zip -DestinationPath "$Root\x" -Force; Remove-Item $zip
  $mongod = Get-ChildItem "$Root" -Recurse -Filter mongod.exe | Select-Object -First 1
}
if (Get-Process mongod -ErrorAction SilentlyContinue) { Write-Host "mongod already running"; exit 0 }
New-Item -ItemType Directory -Force "$Root\data","$Root\log" | Out-Null
Start-Process $mongod.FullName -ArgumentList "--dbpath","$Root\data","--bind_ip","127.0.0.1","--port",$Port,"--logpath","$Root\log\mongod.log" -WindowStyle Hidden
Write-Host "mongod started on 127.0.0.1:$Port"
