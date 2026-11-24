import QtQuick
import QtQuick.Window
import "."

Rectangle {
    id: sb
    property int current: 0
    property real cornerRadius: Theme.radius
    signal select(int index)
    color: Theme.sidebar
    topLeftRadius: cornerRadius
    bottomLeftRadius: cornerRadius

    readonly property var st: backend.stats

    MouseArea {   // drag the window from empty sidebar space
        anchors.fill: parent
        onPressed: Window.window.beginMove()
        onDoubleClicked: Window.window.toggleMax()
    }
    TrafficLights {
        x: 18; y: 19
    }

    Column {
        id: nav
        anchors.top: parent.top
        anchors.topMargin: 58
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.margins: 10
        spacing: 2

        Text {
            text: "Face Engine"
            leftPadding: 10
            bottomPadding: 6
            font.family: Theme.font
            font.pixelSize: 11
            font.weight: Font.DemiBold
            color: Theme.tertiary
        }
        Repeater {
            model: [
                { t: "Live", i: "live", badge: 0 },
                { t: "People", i: "people", badge: sb.st.named || 0 },
                { t: "Unknown", i: "unknown", badge: (sb.st.unnamed || 0) + backend.suggestions.count },
                { t: "Events", i: "bell", badge: 0 },
                { t: "Places", i: "door", badge: svc.proposals.count },
                { t: "Objects", i: "cube", badge: 0 }
            ]
            delegate: SidebarItem {
                width: nav.width
                text: modelData.t
                icon: modelData.i
                badge: modelData.badge
                highlight: index === 2 && backend.suggestions.count > 0
                selected: sb.current === index
                onClicked: sb.select(index)
            }
        }
    }

    Column {
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        anchors.margins: 10
        spacing: 8

        SidebarItem {
            width: parent.width
            text: "Settings"
            icon: "settings"
            selected: sb.current === 99
            onClicked: sb.select(99)
        }
        // engine status card
        Rectangle {
            width: parent.width
            height: 54
            radius: 9
            color: Theme.dark ? "#22FFFFFF" : "#0A000000"
            Row {
                anchors.left: parent.left
                anchors.leftMargin: 12
                anchors.verticalCenter: parent.verticalCenter
                spacing: 10
                Item {
                    width: 10; height: 10
                    anchors.verticalCenter: parent.verticalCenter
                    Rectangle {
                        id: dot
                        anchors.centerIn: parent
                        width: 8; height: 8; radius: 4
                        color: backend.status === "running" ? Theme.green : backend.status === "error" ? Theme.red : Theme.orange
                    }
                    Rectangle {   // pulse
                        anchors.centerIn: parent
                        width: 8; height: 8; radius: width / 2
                        color: "transparent"
                        border.width: 1.5
                        border.color: dot.color
                        visible: backend.status === "running"
                        SequentialAnimation on scale { loops: Animation.Infinite; running: backend.status === "running"
                            NumberAnimation { from: 1; to: 2.4; duration: 1600; easing.type: Easing.OutCubic }
                            PauseAnimation { duration: 400 } }
                        SequentialAnimation on opacity { loops: Animation.Infinite; running: backend.status === "running"
                            NumberAnimation { from: 0.8; to: 0; duration: 1600; easing.type: Easing.OutCubic }
                            PauseAnimation { duration: 400 } }
                    }
                }
                Column {
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: 1
                    Text {
                        text: backend.status === "running" ? "Running" : backend.status === "error" ? "Stopped" : "Starting…"
                        font.family: Theme.font; font.pixelSize: 12; font.weight: Font.DemiBold
                        color: Theme.text
                    }
                    Text {
                        text: backend.status === "running"
                              ? (sb.st.fps || 0).toFixed(0) + " fps · " + (sb.st.tracking || 0) + " tracked"
                              : backend.status === "error" ? "see Settings" : "loading models"
                        font.family: Theme.font; font.pixelSize: 11
                        color: Theme.secondary
                    }
                }
            }
        }
    }
}
