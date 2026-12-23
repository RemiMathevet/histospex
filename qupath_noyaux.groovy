// Détection de noyaux QuPath (WatershedCellDetection, réglages par défaut H&E, noyaux seuls) sur toutes les images
// d'un dossier ; un GeoJSON par image. Arguments : dossier_images dossier_sortie µm_par_pixel
// Lancé par banc_externe.py :  QuPath script qupath_noyaux.groovy --args "[images,sortie,0.25]"
import qupath.lib.images.ImageData
import qupath.lib.images.servers.ImageServers
import qupath.lib.scripting.QP

def dir = new File(args[0]); def out = new File(args[1]); double mpp = args[2] as double
out.mkdirs()
def params = '{"detectionImageBrightfield":"Hematoxylin OD","requestedPixelSizeMicrons":0.5,"backgroundRadiusMicrons":8.0,' +
        '"backgroundByReconstruction":true,"medianRadiusMicrons":0.0,"sigmaMicrons":1.5,"minAreaMicrons":10.0,' +
        '"maxAreaMicrons":400.0,"threshold":0.1,"maxBackground":2.0,"watershedPostProcess":true,"excludeDAB":false,' +
        '"cellExpansionMicrons":0.0,"includeNuclei":true,"smoothBoundaries":true,"makeMeasurements":false}'
dir.listFiles().findAll { it.name.endsWith('.png') }.sort { it.name }.each { f ->
    def outf = new File(out, f.name.replaceAll(/\.png$/, '.geojson'))
    if (outf.exists()) return
    def server = ImageServers.buildServer(f.toURI())
    def imageData = new ImageData(server)
    imageData.setImageType(ImageData.ImageType.BRIGHTFIELD_H_E)
    QP.setBatchProjectAndImage(null, imageData)
    setPixelSizeMicrons(mpp, mpp)
    createFullImageAnnotation(true)
    long t0 = System.nanoTime()
    runPlugin('qupath.imagej.detect.cells.WatershedCellDetection', params)
    double dt = (System.nanoTime() - t0) / 1e9
    def dets = getDetectionObjects()
    exportObjectsToGeoJson(dets, outf.absolutePath, "FEATURE_COLLECTION")
    println "QUPATH ${f.name} ${dets.size()} ${dt}"
    server.close()
}
