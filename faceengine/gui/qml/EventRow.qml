import QtQuick
import "."

// One row of the event feed (48 px): category tile, title, secondary detail, relative time.
Item {
    id: r
    property var m
    signal openPerson(int ident)
    height: 48

    readonly property color tone: m.level === "warn" ? Theme.red
                                  : m.group === "people" ? Theme.accent
                                  : m.group === "places" ? Theme.orange
                                  : m.group === "activity" ? Theme.purple : Theme.gray

    Rectangle {
        anchors.fill: parent
        anchors.topMargin: 2
        anchors.bottomMargin: 2
        radius: 8
        color: ma.containsMouse ? Theme.hover : "transparent"
    }
    Rectangle {
        id: tile
        x: 8
        anchors.verticalCenter: parent.verticalCenter
        width: 26; height: 26; radius: 7
        color: Qt.rgba(r.tone.r, r.tone.g, r.tone.b, Theme.dark ? 0.30 : 0.16)
        Icon { anchors.centerIn: parent; name: r.m.icon || "info"; size: 15; stroke: 1.8; color: r.tone }
    }
    Column {
        anchors.left: tile.right
        anchors.leftMargin: 10
        anchors.right: when.left
        anchors.rightMargin: 10
        anchors.verticalCenter: parent.verticalCenter
        spacing: 1
        Text {
            width: parent.width
            elide: Text.ElideRight
            text: r.m.title || ""
            font.family: Theme.font; font.pixelSize: 13; font.weight: Font.Medium
            color: Theme.text
        }
        Text {
            width: parent.width
            elide: Text.ElideRight
            text: r.m.detail || ""
            visible: text !== ""
            font.family: Theme.font; font.pixelSize: 12
            color: Theme.secondary
        }
    }
    Text {
        id: when
        anchors.right: parent.right
        anchors.rightMargin: 10
        anchors.verticalCenter: parent.verticalCenter
        text: r.m.time || ""
        font.family: Theme.font; font.pixelSize: 11
        color: Theme.tertiary
    }
    MouseArea {
        id: ma
        anchors.fill: parent
        hoverEnabled: true
        cursorShape: r.m.ident > 0 ? Qt.PointingHandCursor : Qt.ArrowCursor
        onClicked: if (r.m.ident > 0) r.openPerson(r.m.ident)
    }
}
