import QtQuick
import QtQuick.Window
import QtQuick.Layouts
import QtQuick.Effects
import QtQuick.Controls.Basic
import QtQuick.Dialogs
import QtCore
import "."

Window {
    id: win
    // Sized to the screen it opens on: never larger than the usable area (the taskbar stays visible), so on
    // a small or highly scaled display it is an ordinary window rather than one that covers everything.
    readonly property var area0: backend.screenArea(0, 0)
    width: Math.min(1380, Math.round(area0.w * 0.94))
    height: Math.min(880, Math.round(area0.h * 0.94))
    minimumWidth: Math.min(1000, area0.w)
    minimumHeight: Math.min(660, area0.h)
    visible: true
    color: "transparent"
    flags: Qt.Window | Qt.FramelessWindowHint
    title: "Face Engine"

    property int page: 0
    // Zoom fills the usable area of the window's screen (a frameless window maximised by the system can
    // cover the taskbar). A system maximise (Win+Up, snap) still counts as maximised.
    property bool zoomed: false
    property rect normalGeometry
    readonly property bool maxed: zoomed || visibility === Window.Maximized || visibility === Window.FullScreen
    readonly property int m: maxed ? 0 : 16          // room for the drop shadow
    function toggleMax() {
        if (visibility === Window.Maximized || visibility === Window.FullScreen) { showNormal(); return }
        if (zoomed) {
            zoomed = false
            x = normalGeometry.x; y = normalGeometry.y
            width = normalGeometry.width; height = normalGeometry.height
            return
        }
        normalGeometry = Qt.rect(x, y, width, height)
        var a = backend.screenArea(x + width / 2, y + height / 2)
        zoomed = true
        x = a.x; y = a.y; width = a.w; height = a.h
    }
    function pickVideo() { videoPicker.open() }
    // dragging a zoomed window puts it back to its normal size first (as Windows does with a maximised one)
    function beginMove() {
        if (zoomed) {
            var cx = x + width / 2
            zoomed = false
            width = normalGeometry.width; height = normalGeometry.height
            x = Math.round(cx - width / 2)
        }
        startSystemMove()
    }

    Component.onCompleted: {
        if (x > -1000) {                        // (dev screenshots place the window off-screen on purpose)
            x = area0.x + Math.round((area0.w - width) / 2)
            y = area0.y + Math.round((area0.h - height) / 2)
        }
    }
    onClosing: backend.shutdown()

    FileDialog {
        id: videoPicker
        title: "Import a video"
        nameFilters: ["Videos (*.mp4 *.m4v *.mov *.avi *.mkv *.webm *.wmv *.mpg *.mpeg *.ts *.mts *.m2ts *.3gp *.flv *.ogv)",
                      "All files (*)"]
        currentFolder: StandardPaths.writableLocation(StandardPaths.MoviesLocation)
        onAccepted: { win.page = 0; backend.importVideo(selectedFile.toString()) }
    }

    RectangularShadow {
        anchors.fill: frame
        radius: frame.radius
        blur: 34
        offset.y: 12
        color: Theme.shadow
        visible: !win.maxed
    }

    Rectangle {
        id: frame
        anchors.fill: parent
        anchors.margins: win.m
        radius: win.maxed ? 0 : Theme.radius
        color: Theme.window

        RowLayout {
            anchors.fill: parent
            spacing: 0
            Sidebar {
                Layout.fillHeight: true
                Layout.preferredWidth: 230
                cornerRadius: frame.radius
                current: win.page
                onSelect: (i) => win.page = i
            }
            Rectangle { Layout.fillHeight: true; Layout.preferredWidth: 1; color: Theme.separator }
            Item {
                id: content
                Layout.fillWidth: true
                Layout.fillHeight: true

                component PageHost: Item {
                    property int index
                    anchors.fill: parent
                    readonly property bool current: win.page === index
                    opacity: current ? 1 : 0
                    visible: opacity > 0.01
                    // incoming page fades/slides in; outgoing page disappears at once (no muddy cross-blend)
                    Behavior on opacity { enabled: current; NumberAnimation { duration: 180; easing.type: Easing.OutQuad } }
                    transform: Translate {
                        y: current ? 0 : 8
                        Behavior on y { enabled: current; NumberAnimation { duration: 240; easing.type: Easing.OutCubic } }
                    }
                }

                PageHost { index: 0; LivePage { anchors.fill: parent; onOpenPerson: (id) => sheet.show(id)
                                                onImportVideo: win.pickVideo(); onShowUnknown: win.page = 2
                                                onTrackObject: { svc.captureStill(); win.page = 5 } } }
                PageHost { index: 1; PeoplePage { anchors.fill: parent; onOpenPerson: (id) => sheet.show(id) } }
                PageHost { index: 2; UnknownPage { anchors.fill: parent; onOpenPerson: (id) => sheet.show(id) } }
                PageHost { index: 3; EventsPage { anchors.fill: parent; onOpenPerson: (id) => sheet.show(id) } }
                PageHost { index: 4; PlacesPage { anchors.fill: parent } }
                PageHost { index: 5; ObjectsPage { anchors.fill: parent } }
                PageHost { index: 99; SettingsPage { anchors.fill: parent; onImportVideo: win.pickVideo() } }
            }
        }

        // drop a video file anywhere on the window to play it
        DropArea {
            id: drop
            anchors.fill: parent
            property bool ok: false
            onEntered: (drag) => {
                ok = drag.hasUrls && drag.urls.length > 0 && backend.isVideoUrl(drag.urls[0].toString())
                drag.accepted = ok
            }
            onExited: ok = false
            onDropped: (d) => {
                var url = d.hasUrls && d.urls.length > 0 ? d.urls[0].toString() : ""
                ok = false
                if (url && backend.isVideoUrl(url)) {
                    d.acceptProposedAction()
                    win.page = 0
                    backend.importVideo(url)
                }
            }
        }
        Rectangle {
            anchors.fill: parent
            anchors.margins: 10
            radius: Theme.radius
            visible: drop.containsDrag && drop.ok
            color: Theme.accentSoft
            border.width: 2
            border.color: Theme.accent
            z: 50
            Column {
                anchors.centerIn: parent
                spacing: 10
                Icon { anchors.horizontalCenter: parent.horizontalCenter; name: "film"; size: 42; stroke: 1.6; color: Theme.accent }
                Text {
                    anchors.horizontalCenter: parent.horizontalCenter
                    text: "Drop to play this video"
                    font.family: Theme.font; font.pixelSize: 16; font.weight: Font.DemiBold
                    color: Theme.text
                }
                Text {
                    anchors.horizontalCenter: parent.horizontalCenter
                    text: "People in it are recognised and learned just like on the camera."
                    font.family: Theme.font; font.pixelSize: 12
                    color: Theme.secondary
                }
            }
        }

        // hairline window border on top of everything
        Rectangle {
            anchors.fill: parent
            radius: parent.radius
            color: "transparent"
            border.width: win.maxed ? 0 : 1
            border.color: Theme.hairline
        }

        // ---------------- startup / error overlay
        Rectangle {
            anchors.fill: parent
            radius: parent.radius
            color: Theme.window
            opacity: backend.status === "running" ? 0 : 1
            visible: opacity > 0.01
            Behavior on opacity { NumberAnimation { duration: 450; easing.type: Easing.InOutQuad } }
            MouseArea { anchors.fill: parent; onPressed: win.startSystemMove() }
            TrafficLights { x: 18; y: 19 }
            Column {
                anchors.centerIn: parent
                spacing: 16
                Rectangle {
                    anchors.horizontalCenter: parent.horizontalCenter
                    width: 84; height: 84; radius: 22
                    gradient: Gradient {
                        GradientStop { position: 0; color: "#2B3447" }
                        GradientStop { position: 1; color: "#161B26" }
                    }
                    Icon { anchors.centerIn: parent; name: "face"; size: 46; stroke: 1.7; color: "#40D2FF" }
                    SequentialAnimation on scale {
                        loops: Animation.Infinite; running: backend.status === "loading"
                        NumberAnimation { to: 1.05; duration: 900; easing.type: Easing.InOutSine }
                        NumberAnimation { to: 1.0; duration: 900; easing.type: Easing.InOutSine }
                    }
                }
                Text {
                    anchors.horizontalCenter: parent.horizontalCenter
                    text: backend.status === "error" ? "Face Engine couldn't start" : "Starting Face Engine"
                    font.family: Theme.font; font.pixelSize: 20; font.weight: Font.Bold
                    color: Theme.text
                }
                Text {
                    anchors.horizontalCenter: parent.horizontalCenter
                    width: 460
                    horizontalAlignment: Text.AlignHCenter
                    wrapMode: Text.WordWrap
                    text: backend.status === "error" ? backend.error
                          : "Loading models onto the RTX GPU, the NPU and the Intel GPU…"
                    font.family: Theme.font; font.pixelSize: 13
                    color: backend.status === "error" ? Theme.red : Theme.secondary
                }
                Spinner {
                    anchors.horizontalCenter: parent.horizontalCenter
                    visible: backend.status === "loading"
                }
            }
        }
    }

    PersonSheet { id: sheet; onGuideRequested: win.page = 0 }

    Toasts {
        id: toasts
        anchors.horizontalCenter: frame.horizontalCenter
        anchors.bottom: frame.bottom
        // above the video transport bar while a video plays on the Live page
        anchors.bottomMargin: win.page === 0 && backend.video.active === true ? 76 : 22
        Behavior on anchors.bottomMargin { NumberAnimation { duration: Theme.normal; easing.type: Easing.OutCubic } }
    }
    Connections { target: backend; function onToast(text, kind) { toasts.push(text, kind) } }

    // ---------------- resize handles (frameless window)
    component Grip: MouseArea {
        property int edges
        hoverEnabled: true
        enabled: !win.maxed
        onPressed: win.startSystemResize(edges)
    }
    Grip { edges: Qt.LeftEdge; x: 0; y: 20; width: win.m + 4; height: parent.height - 40; cursorShape: Qt.SizeHorCursor }
    Grip { edges: Qt.RightEdge; x: parent.width - width; y: 20; width: win.m + 4; height: parent.height - 40; cursorShape: Qt.SizeHorCursor }
    Grip { edges: Qt.TopEdge; x: 20; y: 0; width: parent.width - 40; height: win.m + 3; cursorShape: Qt.SizeVerCursor }
    Grip { edges: Qt.BottomEdge; x: 20; y: parent.height - height; width: parent.width - 40; height: win.m + 4; cursorShape: Qt.SizeVerCursor }
    Grip { edges: Qt.TopEdge | Qt.LeftEdge; x: 0; y: 0; width: 22; height: 22; cursorShape: Qt.SizeFDiagCursor }
    Grip { edges: Qt.TopEdge | Qt.RightEdge; x: parent.width - 22; y: 0; width: 22; height: 22; cursorShape: Qt.SizeBDiagCursor }
    Grip { edges: Qt.BottomEdge | Qt.LeftEdge; x: 0; y: parent.height - 22; width: 22; height: 22; cursorShape: Qt.SizeBDiagCursor }
    Grip { edges: Qt.BottomEdge | Qt.RightEdge; x: parent.width - 22; y: parent.height - 22; width: 22; height: 22; cursorShape: Qt.SizeFDiagCursor }
}
